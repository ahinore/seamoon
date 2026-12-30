//! Clean GLSL ES 3.00 (#version 300 es) shaders for Seamoon's Raw WebGL2 engine.
//! Shared FrameUBO (std140, 52 floats = 208 bytes) eliminates per-mesh uniform uploads!

use crate::materials::{MATERIAL_GLSL, ROOM_LIGHT_GLSL};
use crate::town_shaders;

pub const FULLSCREEN_TRI_VS: &str = r#"#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
"#;

pub(crate) const FRAME_UBO_GLSL: &str = r#"
layout(std140) uniform FrameUBO {
  mat4 uViewProj;
  vec4 uCamPosAlt;       // xyz = camRel, w = camAltKm
  vec4 uPlanetUpTime;    // xyz = earthUp (radial zenith), w = timeSec
  vec4 uCamFwdFov;       // xyz = camFwd, w = tanHalfFov
  vec4 uCamRightAspect;  // xyz = camRight, w = aspect
  vec4 uCamUpPad;        // xyz = camUp (true camera basis up!), w = unused
  vec4 uSunDirInt;       // xyz = sunDir, w = sunIntensity
  vec4 uOriginModMobile; // xyz = originMod, w = mobileFlag (>0.5 mobile)
  vec4 uProjParams;      // x = near, y = far, z = reversedZ (>0.5 revZ), w = viewportH
  vec4 uFlags;           // x = atmoOn, y = cloudsOn, z = underwaterDepthM, w = exposure
  vec4 uCity;            // x = neon-megacity amount around camera (0..1), y = city ground altitude km, z = rivers brown with silt (0..1)
  vec4 uAirX;            // the box of air that clouds are taken from: its first side, and the place of the Earth's centre on it, km
  vec4 uAirZ;            // the same for the other side
  vec4 uAirInfo;         // x = share of the state to come, y = more or less water, g/kg, z = climb of the billows, km, w = the part of y that was wished for
  vec4 uMoon;            // xyz = towards the moon
};
const float CLOUD_MAP_KM = 36.0;
const float CLOUD_MAP_H = 1.5;
// Moonlit night floor of clouds and of the globe seen from afar
const vec3 NIGHT_AMB = vec3(0.0040, 0.0068, 0.0140);
// Light on what faces `n` once the sun has gone: the glow that is left in the sky, stars and the moon, as bright as eyes
// used to the dark find them. `day`: 1 by day. From space the night side stays dark
vec3 nightLight(vec3 n, float day) {
  vec3 up = uPlanetUpTime.xyz, sun = uSunDirInt.xyz;
  float h = dot(up, sun), moonUp = smoothstep(-0.10, 0.25, dot(up, uMoon.xyz));
  float dusk = smoothstep(-0.36, -0.10, h) * (1.0 - smoothstep(0.0, 0.14, h));
  vec3 west = normalize(sun - up * (h - 0.35));
  vec3 l = vec3(0.0270, 0.0385, 0.0660) * (0.75 + 0.25 * dot(n, up))
         + vec3(0.0420, 0.0550, 0.0780) * moonUp * max(dot(n, uMoon.xyz) * 0.8 + 0.2, 0.0)
         + vec3(0.0340, 0.0430, 0.0700) * dusk * (0.60 + 0.40 * dot(n, west));
  return mix(l, NIGHT_AMB, smoothstep(60.0, 400.0, uCamPosAlt.w)) * (1.0 - day);
}
"#;

/// Distant terrain is coarser than the ground that roads and rails were laid on and would bury
/// them. Slides a point along its line of sight, so that only its depth changes. Roads, rails and
/// the traffic on them must share this, or the traffic would sink into the road.
pub const OVER_GROUND_GLSL: &str = r#"
vec3 overCoarseGround(vec3 p) {
  vec3 toCam = uCamPosAlt.xyz - p;
  float d = length(toCam);
  float steep = smoothstep(0.04, 0.35, dot(toCam, uPlanetUpTime.xyz) / max(d, 1.0));
  return p + toCam * (0.014 * steep * smoothstep(350.0, 1400.0, d));
}
"#;

/// World-Anchored Sun Shadow Map Sampling (Hardware PCF + Grazing Lift + Smooth Cascade Fade).
pub const SHADOW_COMMON_GLSL: &str = r#"
layout(std140) uniform ShadowUBO {
  mat4 uShadowVP[3];
  vec4 uShadowParams; // x = enabled, y = invMapSize, z = r0, w = radius of the map of far woods, if there is one
  vec4 uShadowRadii;  // x = r0, y = r1, z = r2, w = strength
  // The fine map of leaves around the eye: its axes and height, for places as they are here, 0..1 across it
  vec4 uLeafX;
  vec4 uLeafY;
  vec4 uLeafZ;
  vec4 uLeafInfo; // x = 1 if there is one, y = 1 / texels
  mat4 uWoodsVP;
};
uniform highp sampler2DArrayShadow uShadowMap;
#ifdef SPLATS
uniform highp sampler2D uLeafShade;
#endif

float sIgn(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

mat4 shadowVP(int layer) { return layer == 3 ? uWoodsVP : uShadowVP[layer]; }

float sampleCascadePcf(int layer, vec3 wPos, vec3 N, vec3 sunDir, float radius) {
  float ndl = max(dot(N, sunDir), 0.0);
  float graze = sqrt(max(0.0, 1.0 - ndl * ndl));
  float texelM = (2.0 * radius) * uShadowParams.y;
  // Normal + sun-direction lift (prevents self-shadowing acne on steep slopes & grazing sun)
  // In the middle map a texel is as wide as a small tree is high: with the full lift those would throw no shadow
  float lift = layer == 0 ? 2.0 : layer == 1 ? 0.45 : layer == 3 ? 0.25 : 1.0;
  vec3 lifted = wPos + (N * (texelM * (1.25 + 1.85 * graze)) + sunDir * (texelM * 0.70)) * lift;
  vec3 sc = (shadowVP(layer) * vec4(lifted, 1.0)).xyz;
  if (sc.z <= 0.0 || sc.z >= 0.999) return 1.0;

  float ang = sIgn(gl_FragCoord.xy) * 6.2831853;
  float ca = cos(ang), sa = sin(ang);
  mat2 rot = mat2(ca, -sa, sa, ca);
  float spread = uShadowParams.y * 1.15;

  float s = 0.0;
  s += textureGrad(uShadowMap, vec4(sc.xy + rot * vec2(-0.62, -0.35) * spread, float(layer), sc.z), vec2(0.0), vec2(0.0));
  s += textureGrad(uShadowMap, vec4(sc.xy + rot * vec2( 0.65, -0.28) * spread, float(layer), sc.z), vec2(0.0), vec2(0.0));
  s += textureGrad(uShadowMap, vec4(sc.xy + rot * vec2(-0.32,  0.64) * spread, float(layer), sc.z), vec2(0.0), vec2(0.0));
  s += textureGrad(uShadowMap, vec4(sc.xy + rot * vec2( 0.36,  0.61) * spread, float(layer), sc.z), vec2(0.0), vec2(0.0));
  return s * 0.25;
}

// Beyond the second map: that of the far woods, and round it the widest one
float farShadow(vec3 wPos, vec3 N, vec3 sunDir) {
  float m3 = 9.0;
  if (uShadowParams.w > 1.0) {
    vec3 sc3 = (uWoodsVP * vec4(wPos, 1.0)).xyz;
    vec2 e3 = abs(sc3.xy - 0.5) * 2.0;
    m3 = sc3.z > 0.0 && sc3.z < 1.0 ? max(e3.x, e3.y) : 9.0;
  }
  float s3 = m3 < 0.97 ? sampleCascadePcf(3, wPos, N, sunDir, uShadowParams.w) : 1.0;
  if (m3 <= 0.80) return s3;
  float s2 = 1.0;
  if (uShadowRadii.z > 1.0) {
    vec3 sc2 = (uShadowVP[2] * vec4(wPos, 1.0)).xyz;
    vec2 e2 = abs(sc2.xy - 0.5) * 2.0;
    float m2 = max(e2.x, e2.y);
    if (m2 < 0.98 && sc2.z > 0.0 && sc2.z < 1.0) s2 = mix(sampleCascadePcf(2, wPos, N, sunDir, uShadowRadii.z), 1.0, smoothstep(0.80, 0.98, m2));
  }
  return mix(s3, s2, smoothstep(0.80, 0.97, m3));
}

float sunShadowMaps(vec3 wPos, vec3 N, vec3 sunDir) {
  if (uShadowParams.x < 0.5 || uShadowRadii.w <= 0.001) return 1.0;
  vec3 sc0 = (uShadowVP[0] * vec4(wPos, 1.0)).xyz;
  vec2 e0 = abs(sc0.xy - 0.5) * 2.0;
  float m0 = max(e0.x, e0.y);
  if (m0 < 0.97 && sc0.z > 0.0 && sc0.z < 1.0) {
    float s0 = sampleCascadePcf(0, wPos, N, sunDir, uShadowRadii.x);
    if (m0 > 0.66) {
      float s1 = sampleCascadePcf(1, wPos, N, sunDir, uShadowRadii.y);
      s0 = mix(s0, s1, smoothstep(0.66, 0.97, m0));
    }
    return mix(1.0, s0, uShadowRadii.w);
  }
  vec3 sc1 = (uShadowVP[1] * vec4(wPos, 1.0)).xyz;
  vec2 e1 = abs(sc1.xy - 0.5) * 2.0;
  float m1 = max(e1.x, e1.y);
  if (m1 < 0.97 && sc1.z > 0.0 && sc1.z < 1.0) {
    float s1 = sampleCascadePcf(1, wPos, N, sunDir, uShadowRadii.y);
    if (m1 > 0.70) s1 = mix(s1, farShadow(wPos, N, sunDir), smoothstep(0.70, 0.97, m1));
    return mix(1.0, s1, uShadowRadii.w);
  }
  return mix(1.0, farShadow(wPos, N, sunDir), uShadowRadii.w);
}

// Sun between leaves, from the splats of the trees around; `near` is how much of what lies just above counts as the thing itself
float leafShade(vec3 p, float near) {
#ifdef SPLATS
  if (uLeafInfo.x < 0.5) return 1.0;
  vec2 uv = vec2(dot(p, uLeafX.xyz) + uLeafX.w, dot(p, uLeafY.xyz) + uLeafY.w);
  float edge = 1.0 - smoothstep(0.80, 0.98, max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0);
  if (edge <= 0.0) return 1.0;
  float here = dot(p, uLeafZ.xyz) + uLeafZ.w;
  float turn = sIgn(gl_FragCoord.xy) * 6.2831853, wide = 1.3, open = 0.0;
  // The sun is no point: what hangs higher throws a softer shadow
  // How high is asked in four places: from one alone it would jump whenever a single leaf swings by
  float over = 0.0;
  for (int k = 0; k < 4; k++) {
    vec2 o = vec2(float(k & 1), float(k >> 1)) * 6.0 - 3.0;
    over += clamp(texture(uLeafShade, uv + o * uLeafInfo.y).r - here, 0.0, 24.0) * 0.25;
  }
  wide += clamp(over * 0.10, 0.0, 2.2);
  for (int k = 0; k < 5; k++) {
    float a = turn + float(k) * 2.4, r = sqrt((float(k) + 0.5) / 5.0) * wide;
    open += 1.0 - smoothstep(near, near + 0.45, texture(uLeafShade, uv + vec2(cos(a), sin(a)) * (r * uLeafInfo.y)).r - here);
  }
  return mix(1.0, open / 5.0, edge * uShadowRadii.w);
#else
  return 1.0;
#endif
}

float sampleSunShadow(vec3 wPos, vec3 N, vec3 sunDir) {
  return sunShadowMaps(wPos, N, sunDir) * leafShade(wPos, 0.12);
}
"#;

/// Dynamic Nighttime 3D City Lights UBO (binding = 2, up to 16 nearest streetlamps & commercial neon signs).
/// Zero cost during daytime (`uCityLightMeta.x < 0.5`).
pub const CITY_LIGHT_COMMON_GLSL: &str = r#"
layout(std140) uniform CityLightUBO {
  vec4 uCityLightPosRad[16]; // xyz = origin-relative world pos, w = influence radius (m)
  vec4 uCityLightCol[16];    // rgb = linear HDR color, w = intensity * nightStrength * edgeFade
  vec4 uCityLightMeta;       // x = active count (0..16), y = nightStrength (0..1)
};

vec3 evalCityLights(vec3 wPos, vec3 N, vec3 V, float rough, vec3 albedo) {
  int cnt = int(uCityLightMeta.x + 0.5);
  vec3 sum = vec3(0.0);
  if (uCityLightMeta.z > 0.5) {
    // Headlights: a wide, flat beam with a sharp upper edge and two bright middles
    vec3 to = wPos - uCityLightPosRad[14].xyz, ahead = uCityLightPosRad[15].xyz;
    float far = dot(to, ahead);
    if (far > 0.0 && far < 90.0) {
      vec3 up = normalize(uPlanetUpTime.xyz), right = normalize(cross(ahead, up)), top = cross(right, ahead);
      float x = dot(to, right) / (far + 0.3), y = dot(to, top) / (far + 0.3);
      vec2 mid = vec2((abs(x) - 0.10) / 0.16, (y + 0.02) / 0.09);
      float beam = exp(-x * x * 7.0 - max(-y, 0.0) * 3.5) * (1.0 - smoothstep(-0.01, 0.07, y)) + 1.6 * exp(-dot(mid, mid));
      float facing = clamp((0.35 - dot(N, normalize(to))) / 1.35, 0.0, 1.0);
      sum += vec3(1.0, 0.93, 0.80) * albedo * (beam * facing * 15.0 * uCityLightMeta.y * (1.0 - smoothstep(40.0, 90.0, far)) / (1.0 + far * far * 0.012) * smoothstep(0.0, 5.0, far));
    }
  }
  if (cnt <= 0) return sum;
  float specPow = mix(42.0, 10.0, rough);
  float specStr = mix(0.36, 0.05, rough);
  for (int i = 0; i < 16; i++) {
    if (i >= cnt) break;
    vec4 pr = uCityLightPosRad[i];
    vec4 ci = uCityLightCol[i];
    vec3 toL = pr.xyz - wPos;
    float d2 = dot(toL, toL);
    float r = pr.w;
    if (d2 >= r * r) continue;
    float d = sqrt(max(d2, 0.04));
    vec3 L = toL / d;
    float u = clamp(1.0 - d2 / (r * r), 0.0, 1.0);
    float atten = (u * u) / (1.0 + d2 * 0.020);
    float ndl = clamp((dot(N, L) + 0.22) / 1.22, 0.0, 1.0);
    vec3 H = normalize(L + V);
    float sp = pow(max(dot(N, H), 0.0), specPow) * specStr * max(dot(N, L), 0.0);
    sum += ci.rgb * (ci.w * atten) * (albedo * ndl + vec3(sp));
  }
  return sum;
}
"#;

pub(crate) const ATMO_COMMON_GLSL: &str = r#"
const float ATMO_RE = 6371.0;
const float ATMO_RA = 6471.0;
const float ATMO_PI = 3.14159265359;
const vec3 ATMO_RAYLEIGH_S = vec3(5.802e-3, 13.558e-3, 33.100e-3);
const float ATMO_MIE_S = 3.996e-3;
const float ATMO_MIE_A = 4.400e-3;
const float ATMO_MIE_E = ATMO_MIE_S + ATMO_MIE_A;
const vec3 ATMO_OZONE_A = vec3(0.650e-3, 1.881e-3, 0.085e-3);
const float ATMO_HR = 8.0;
const float ATMO_HM = 1.2;
const float ATMO_MIE_G = 0.78;
const vec3 ATMO_GROUND_ALBEDO = vec3(0.16, 0.20, 0.25);

vec2 atmoRaySphere(vec3 ro, vec3 rd, float r) {
  float tMid = -dot(ro, rd);
  vec3 q = ro + rd * tMid;
  float qLen = length(q);
  float diff = r - qLen;
  if (diff < 0.0) return vec2(-1.0);
  float halfChord = sqrt(diff * (r + qLen));
  return vec2(tMid - halfChord, tMid + halfChord);
}

void atmoMedium(float hKm, out vec3 scatterR, out float scatterM, out vec3 extinction) {
  float h = max(hKm, 0.0);
  float dR = exp(-h / ATMO_HR);
  float dM = exp(-h / ATMO_HM);
  float dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  scatterR = ATMO_RAYLEIGH_S * dR;
  scatterM = ATMO_MIE_S * dM;
  extinction = scatterR + vec3(ATMO_MIE_E * dM) + ATMO_OZONE_A * dO;
}

float atmoPhaseR(float cosTheta) {
  return (3.0 / (16.0 * ATMO_PI)) * (1.0 + cosTheta * cosTheta);
}

float atmoPhaseM(float cosTheta, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * ATMO_PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}

vec2 atmoTransmittanceUv(float rKm, float mu) {
  float r = clamp(rKm, ATMO_RE, ATMO_RA);
  float H = sqrt(max(0.0, ATMO_RA * ATMO_RA - ATMO_RE * ATMO_RE));
  float rho = sqrt(max(0.0, r * r - ATMO_RE * ATMO_RE));
  float disc = max(0.0, r * r * (mu * mu - 1.0) + ATMO_RA * ATMO_RA);
  float d = max(0.0, -r * mu + sqrt(disc));
  float dMin = ATMO_RA - r;
  float dMax = rho + H;
  return vec2(clamp((d - dMin) / max(dMax - dMin, 1e-5), 0.0, 1.0), clamp(rho / max(H, 1e-5), 0.0, 1.0));
}

vec3 sampleTransmittance(sampler2D tLut, float rKm, float mu) {
  // The sun goes out below the horizon, which lies lower from high up
  float dip = -sqrt(max(1.0 - pow(ATMO_RE / max(rKm, ATMO_RE), 2.0), 0.0));
  return textureLod(tLut, atmoTransmittanceUv(rKm, mu), 0.0).rgb * smoothstep(dip - 0.10, dip - 0.01, mu);
}

vec3 sampleMultiScatter(sampler2D msLut, float rKm, float muSun) {
  vec2 uv = vec2(clamp(muSun * 0.5 + 0.5, 0.0, 1.0), clamp((rKm - ATMO_RE) / (ATMO_RA - ATMO_RE), 0.0, 1.0));
  return textureLod(msLut, uv, 0.0).rgb;
}

vec2 skyDirToUv(vec3 dir, vec3 up, vec3 sunDir) {
  float elev = asin(clamp(dot(dir, up), -1.0, 1.0));
  vec3 sunProj = sunDir - up * dot(sunDir, up);
  float spLen = length(sunProj);
  vec3 fwdH = spLen > 1e-4 ? sunProj / spLen
                           : normalize(cross(abs(up.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up));
  vec3 rightH = cross(up, fwdH);
  vec3 dProj = dir - up * dot(dir, up);
  float ax = dot(dProj, fwdH);
  float ay = dot(dProj, rightH);
  float azim = (abs(ax) + abs(ay) > 1e-6) ? atan(ay, ax) : 0.0;
  float u = azim / (2.0 * ATMO_PI) + 0.5;
  float sgn = elev >= 0.0 ? 1.0 : -1.0;
  float v = 0.5 + 0.5 * sgn * sqrt(abs(elev) / (0.5 * ATMO_PI));
  return vec2(fract(u), clamp(v, 0.002, 0.998));
}

vec3 integrateAtmosphere(
  sampler2D tLut, sampler2D msLut,
  vec3 roKm, vec3 rd, float tMaxKm, vec3 sunDir, float sunIntensity,
  int numSteps, out vec3 outTransmittance
) {
  outTransmittance = vec3(1.0);
  vec2 tAtmo = atmoRaySphere(roKm, rd, ATMO_RA);
  if (tAtmo.y <= 0.0) return vec3(0.0);
  float tStart = max(tAtmo.x, 0.0);
  float tEnd = min(tAtmo.y, tMaxKm);
  vec2 tPlanet = atmoRaySphere(roKm, rd, ATMO_RE);
  if (tPlanet.x > 0.0 && tPlanet.x < tEnd) tEnd = tPlanet.x;
  if (tEnd <= tStart) return vec3(0.0);

  float cosTheta = dot(rd, sunDir);
  float phR = atmoPhaseR(cosTheta);
  float phM = atmoPhaseM(cosTheta, ATMO_MIE_G);
  vec3 lum = vec3(0.0);
  vec3 trans = vec3(1.0);
  float span = tEnd - tStart;
  float tPrev = 0.0;

  for (int i = 1; i <= 24; i++) {
    if (i > numSteps) break;
    float s = float(i) / float(numSteps);
    float tCurr = span * (0.3 * s + 0.7 * s * s);
    float dt = tCurr - tPrev;
    float tMid = tStart + 0.5 * (tPrev + tCurr);
    tPrev = tCurr;

    vec3 p = roKm + rd * tMid;
    float r = length(p);
    vec3 upP = p / max(r, 1e-4);
    vec3 scatR; float scatM; vec3 ext;
    atmoMedium(r - ATMO_RE, scatR, scatM, ext);

    float muSun = dot(upP, sunDir);
    vec2 tSunPlanet = atmoRaySphere(p, sunDir, ATMO_RE - 0.05);
    float shadow = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;
    vec3 transSun = sampleTransmittance(tLut, r, muSun);
    vec3 ms = sampleMultiScatter(msLut, r, muSun);
    vec3 S = ((scatR * phR + vec3(scatM * phM)) * transSun * shadow + (scatR + vec3(scatM)) * ms) * sunIntensity;
    vec3 stepTrans = exp(-ext * dt);
    lum += trans * ((S - S * stepTrans) / max(ext, vec3(1e-7)));
    trans *= stepTrans;
  }
  outTransmittance = trans;
  return lum;
}
"#;

pub(crate) const PERIODIC_NOISE_GLSL: &str = r#"
float pHash3(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}

vec4 pNoise3Grad(vec3 x, float period) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec3 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  vec3 i0 = mod(i, period);
  vec3 i1 = mod(i + 1.0, period);

  float a = pHash3(vec3(i0.x, i0.y, i0.z));
  float b = pHash3(vec3(i1.x, i0.y, i0.z));
  float c = pHash3(vec3(i0.x, i1.y, i0.z));
  float d = pHash3(vec3(i1.x, i1.y, i0.z));
  float e = pHash3(vec3(i0.x, i0.y, i1.z));
  float g = pHash3(vec3(i1.x, i0.y, i1.z));
  float h = pHash3(vec3(i0.x, i1.y, i1.z));
  float k = pHash3(vec3(i1.x, i1.y, i1.z));

  float k0 = a;
  float k1 = b - a;
  float k2 = c - a;
  float k3 = e - a;
  float k4 = a - b - c + d;
  float k5 = a - c - e + h;
  float k6 = a - b - e + g;
  float k7 = -a + b + c - d + e - g - h + k;

  float val = k0 + k1*u.x + k2*u.y + k3*u.z + k4*u.x*u.y + k5*u.y*u.z + k6*u.z*u.x + k7*u.x*u.y*u.z;
  vec3 grad = du * vec3(
    k1 + k4*u.y + k6*u.z + k7*u.y*u.z,
    k2 + k5*u.z + k4*u.x + k7*u.z*u.x,
    k3 + k6*u.x + k5*u.y + k7*u.x*u.y
  );
  return vec4(val, grad);
}

// Rotates every octave off the noise lattice so value noise never lines up into square blobs.
const mat3 kOctRot = mat3(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);

// Low-frequency cumulus field shared 1:1 by `clouds_fs` and the ground cloud shadows.
float cumulusBase(vec3 pKm, float timeSec) {
  vec3 q = kOctRot * (pKm * 0.24) + vec3(timeSec * 0.012, 0.0, timeSec * 0.007);
  vec4 c0 = pNoise3Grad(q, 128.0);
  float c1 = pNoise3Grad(kOctRot * (q * 2.4 + c0.yzw * 0.30) + vec3(3.1, 7.2, 1.9), 256.0).x;
  return c0.x * 0.64 + c1 * 0.36;
}

// Share of the clouds with a body that is shown, `km` away
float cloudsKept(float km, float camAltKm) {
  return (1.0 - smoothstep(65.0, 108.0, camAltKm)) * (1.0 - smoothstep(90.0 + camAltKm, 150.0 + camAltKm, km));
}

// Turn of the weather around the globe per second, some 50 m/s
const float CLOUD_DRIFT = 0.000008;

// How thick the great weather systems are at `up`: the same as `wind::systems`, by which rain falls. Finer patterns
// are laid over them at `p`, or at `swept` where they shall be drawn out as the systems are
float weatherSystems(vec3 up, float timeSec, out vec3 p, out vec3 swept) {
  float a = timeSec * CLOUD_DRIFT, ca = cos(a), sa = sin(a);
  p = vec3(up.x * ca - up.z * sa, up.y, up.x * sa + up.z * ca);
  float lat = abs(p.y);
  float belt = 0.72 + 0.40 * exp(-pow((lat - 0.56) / 0.24, 2.0)) + 0.36 * exp(-pow(lat / 0.14, 2.0)) - 0.28 * exp(-pow((lat - 0.30) / 0.11, 2.0));
  vec3 w = vec3(pNoise3Grad(p * 3.8 + vec3(1.7, 3.1, 2.3), 128.0).x, pNoise3Grad(p * 3.8 + vec3(5.3, 1.9, 7.1), 128.0).x, pNoise3Grad(p * 3.8 + vec3(8.9, 6.2, 4.4), 128.0).x) - 0.5;
  swept = kOctRot * (p + w * 0.26);
  vec4 n1 = pNoise3Grad(swept * 6.5, 128.0);
  swept = kOctRot * (swept + n1.yzw * 0.020);
  vec4 n2 = pNoise3Grad(swept * 15.0 + vec3(3.2, 7.8, 1.4), 256.0);
  swept = kOctRot * (swept + n2.yzw * 0.010);
  float n3 = pNoise3Grad(swept * 34.0 + vec3(9.1, 2.5, 6.3), 512.0).x;
  float n4 = pNoise3Grad(kOctRot * swept * 82.0, 1024.0).x;
  return (n1.x * 0.42 + n2.x * 0.26 + n3 * 0.16 + n4 * 0.10 + 0.03) * belt;
}

// More or less water in the air than usual, g/kg. All clouds follow it, near ones and those painted on the globe
float weatherWater(float systems, vec3 p) {
  // Between the great systems clouds stand in fields some tens of km wide, with open sky around them
  vec4 a = pNoise3Grad(kOctRot * p * 34.0 + 2.3, 256.0);
  vec4 b = pNoise3Grad(kOctRot * (p + a.yzw * 0.0035) * 88.0 + 6.1, 512.0);
  float field = smoothstep(0.40, 0.60, a.x * 0.52 + b.x * 0.48);
  return mix(-0.75, 0.06, max(field, smoothstep(0.46, 0.58, systems))) + mix(-0.10, 0.30, smoothstep(0.38, 0.60, systems)) + 0.62 * smoothstep(0.53, 0.62, systems)
       + (pNoise3Grad(p * 260.0, 1024.0).x - 0.5) * 0.30 + (pNoise3Grad(kOctRot * p * 730.0, 2048.0).x - 0.5) * 0.26;
}

// Clouds seen from afar: the share of the sky they cover, and how bright their tops are. `more` is what was wished for in
// the menu
vec2 orbitalClouds(vec3 up, float timeSec, float more, float km) {
  vec3 p, swept;
  float low = weatherSystems(up, timeSec, p, swept);
  // From far away the great systems, drawn out by the wind; from closer by the single clouds of which they consist
  float single = 1.0 - smoothstep(700.0, 3600.0, km);
  vec4 comb = pNoise3Grad(swept * 190.0, 1024.0);
  float whole = smoothstep(0.44, 0.70, low + more * 0.4 + (comb.x - 0.5) * 0.06) * 0.94 + 0.04;
  if (single <= 0.0) return vec2(whole, 1.0);
  float w = weatherWater(low, p) + more;
  // Measured on the box of air that near clouds are taken from (`convection`)
  float share = 0.09 * smoothstep(-0.95, -0.40, w) + 0.11 * smoothstep(-0.4, 0.3, w) + 0.74 * smoothstep(0.22, 0.62, w);
  // Clouds of a few km stand out from close by. From farther off they melt into the field they belong to, and what shows
  // is how the wind has drawn the fields out and heaped them up
  float one = 1.0 - smoothstep(220.0, 900.0, km), small = 1.0 - smoothstep(110.0, 420.0, km);
  vec3 bent = swept + comb.yzw * 0.0011;
  float drawn = (comb.x - 0.5) * 0.75 + (pNoise3Grad(kOctRot * bent * 430.0, 2048.0).x - 0.5) * 0.62;
  vec4 heap = pNoise3Grad(kOctRot * p * 1250.0, 4096.0);
  float n = mix(drawn, (pNoise3Grad(kOctRot * p * 390.0, 2048.0).x - 0.5) * 0.65, one) + (heap.x - 0.5) * mix(0.42, 1.15, one)
          + (pNoise3Grad(p * 3300.0 + heap.yzw * 0.35, 4096.0).x - 0.5) * mix(0.10, 0.95, small);
  // Smaller than a pixel only their mean shows
  float soft = mix(0.26, 0.62, smoothstep(200.0, 1000.0, km));
  float cover = smoothstep(-soft, soft, (share - 0.5) * 1.5 + n);
  return vec2(mix(whole, cover, single), mix(1.0, 0.90 + 0.22 * clamp(n, -0.5, 0.5), single));
}
"#;

/// Shared physically-based nature helpers inspired by `lightweightvk_ai`:
/// - PROSPECT/LOPEX leaf transmission spectrum & multi-bounce colored AO (Jimenez 2016)
/// - Ghost-of-Tsushima flowing downwind meadow gust fronts (`evalWindGust`)
/// - Real-time drifting cumulus cloud shadow projection (`evalCloudShadow`) synced 1:1 with `clouds_fs`!
pub const NATURE_COMMON_GLSL: &str = r#"
const vec3 kLeafTransmission = vec3(1.30, 1.20, 0.05);
const vec3 kFoliageAlbedo = vec3(0.16, 0.235, 0.04);

vec3 multiBounceAO(float ao, vec3 albedo) {
  vec3 a =  2.0404 * albedo - 0.3324;
  vec3 b = -4.7951 * albedo + 0.6417;
  vec3 c =  2.7552 * albedo + 0.6903;
  return max(vec3(ao), ((ao * a + b) * ao + c) * ao);
}

float nHash2(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float nVal2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(nHash2(i), nHash2(i + vec2(1.0, 0.0)), u.x),
    mix(nHash2(i + vec2(0.0, 1.0)), nHash2(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

// Flowing downwind gust fronts across meadows, forests & 3D grass (0 = calm, 1 = sunlit gust wave)
float evalWindGust(vec2 surfXY, float timeSec) {
  vec2 dir = vec2(0.84, 0.54);
  float f1 = nVal2((surfXY - dir * (7.2 * timeSec)) * 0.0085 + vec2(3.1, 1.4));
  float f2 = nVal2((surfXY - dir * (10.5 * timeSec)) * 0.022  + vec2(1.7, 8.3));
  float swell = 0.5 + 0.5 * sin(dot(surfXY, dir) * 0.055 - timeSec * 1.65 + f1 * 3.8);
  return clamp(smoothstep(0.24, 0.86, f1 * 0.50 + f2 * 0.28 + swell * 0.22), 0.0, 1.0);
}

#ifndef NO_CLOUDS
// How far the clouds painted on the globe take the place of those that have a body: the rest of what `cloud_march_fs` shows
float cloudsAfar(float km, float camAltKm) {
  float near = cloudsKept(km, camAltKm) * clamp(1.0 + (uAirInfo.y - uAirInfo.w) / 2.4, 0.0, 1.0);
  return (1.0 - near) * smoothstep(1.5, 4.0, camAltKm);
}

uniform sampler2D uCloudMap;
// Sunlight that the clouds let through, looked up on the map of this frame where the sunbeam meets the level of their bases
float evalCloudShadow(vec3 roKm, vec3 up, vec3 sunDir, float timeSec, float cloudsOn, float camAltKm) {
  if (cloudsOn < 0.5 || camAltKm > 48.0) return 1.0;
  float mu = dot(up, sunDir);
  if (mu <= 0.02) return 1.0;
  float hKm = length(roKm) - ATMO_RE;
  vec3 p = roKm + sunDir * ((CLOUD_MAP_H - hKm) / max(mu, 0.12)) - uPlanetUpTime.xyz * (ATMO_RE + CLOUD_MAP_H);
  vec2 spot = vec2(dot(p, uAirX.xyz), dot(p, uAirZ.xyz)) / (2.0 * CLOUD_MAP_KM);
  float edge = smoothstep(0.5, 0.42, max(abs(spot.x), abs(spot.y)));
  float vis = mix(0.80, textureLod(uCloudMap, spot + 0.5, 0.0).r, edge);
  float fade = (1.0 - smoothstep(26.0, 46.0, camAltKm)) * smoothstep(0.02, 0.14, mu) * (1.0 - smoothstep(1.6, 3.2, hKm));
  return mix(1.0, 0.16 + 0.84 * vis, fade);
}
#endif
"#;

pub const TRANSMITTANCE_FS: &str = concat!(
    "#version 300 es\nprecision highp float;\nin vec2 vUv;\nout vec4 fragColor;\n",
    r#"
const float ATMO_RE = 6371.0;
const float ATMO_RA = 6471.0;
const vec3 ATMO_RAYLEIGH_S = vec3(5.802e-3, 13.558e-3, 33.100e-3);
const float ATMO_MIE_E = 8.396e-3;
const vec3 ATMO_OZONE_A = vec3(0.650e-3, 1.881e-3, 0.085e-3);

vec2 atmoRaySphere(vec3 ro, vec3 rd, float r) {
  float tMid = -dot(ro, rd);
  vec3 q = ro + rd * tMid;
  float qLen = length(q);
  float diff = r - qLen;
  if (diff < 0.0) return vec2(-1.0);
  float halfChord = sqrt(diff * (r + qLen));
  return vec2(tMid - halfChord, tMid + halfChord);
}

void main() {
  float H = sqrt(max(0.0, ATMO_RA * ATMO_RA - ATMO_RE * ATMO_RE));
  float rho = H * vUv.y;
  float r = sqrt(rho * rho + ATMO_RE * ATMO_RE);
  float dMin = ATMO_RA - r;
  float dMax = rho + H;
  float d = dMin + vUv.x * (dMax - dMin);
  float mu = clamp((d <= 1e-5) ? 1.0 : (H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);

  vec3 ro = vec3(0.0, r, 0.0);
  vec3 rd = vec3(sqrt(max(0.0, 1.0 - mu * mu)), mu, 0.0);
  float tEnd = max(atmoRaySphere(ro, rd, ATMO_RA).y, 0.0);
  const int N = 40;
  float dt = tEnd / float(N);
  vec3 od = vec3(0.0);
  for (int i = 0; i < N; i++) {
    vec3 p = ro + rd * ((float(i) + 0.5) * dt);
    float h = max(length(p) - ATMO_RE, 0.0);
    vec3 ext = ATMO_RAYLEIGH_S * exp(-h / 8.0)
             + vec3(ATMO_MIE_E * exp(-h / 1.2))
             + ATMO_OZONE_A * max(0.0, 1.0 - abs(h - 25.0) / 15.0);
    od += ext * dt;
  }
  fragColor = vec4(exp(-od), 1.0);
}
"#
);

pub const MULTISCATTER_FS: &str = concat!(
    "#version 300 es\nprecision highp float;\nin vec2 vUv;\nuniform sampler2D uTransmittanceLut;\nout vec4 fragColor;\n",
    r#"
const float ATMO_RE = 6371.0;
const float ATMO_RA = 6471.0;
const float ATMO_PI = 3.14159265359;
const vec3 ATMO_RAYLEIGH_S = vec3(5.802e-3, 13.558e-3, 33.100e-3);
const float ATMO_MIE_S = 3.996e-3;
const float ATMO_MIE_E = 8.396e-3;
const vec3 ATMO_OZONE_A = vec3(0.650e-3, 1.881e-3, 0.085e-3);
const vec3 ATMO_GROUND_ALBEDO = vec3(0.16, 0.20, 0.25);

vec2 atmoRaySphere(vec3 ro, vec3 rd, float r) {
  float tMid = -dot(ro, rd);
  vec3 q = ro + rd * tMid;
  float qLen = length(q);
  float diff = r - qLen;
  if (diff < 0.0) return vec2(-1.0);
  float halfChord = sqrt(diff * (r + qLen));
  return vec2(tMid - halfChord, tMid + halfChord);
}

vec3 sampleTransmittance(sampler2D tLut, float rKm, float mu) {
  float r = clamp(rKm, ATMO_RE, ATMO_RA);
  float H = sqrt(max(0.0, ATMO_RA * ATMO_RA - ATMO_RE * ATMO_RE));
  float rho = sqrt(max(0.0, r * r - ATMO_RE * ATMO_RE));
  float disc = max(0.0, r * r * (mu * mu - 1.0) + ATMO_RA * ATMO_RA);
  float d = max(0.0, -r * mu + sqrt(disc));
  return textureLod(tLut, vec2(clamp((d - (ATMO_RA - r)) / max(rho + H - (ATMO_RA - r), 1e-5), 0.0, 1.0), clamp(rho / max(H, 1e-5), 0.0, 1.0)), 0.0).rgb;
}

void main() {
  float muSun = clamp(vUv.x * 2.0 - 1.0, -1.0, 1.0);
  float r = mix(ATMO_RE + 0.02, ATMO_RA - 0.02, vUv.y);
  vec3 ro = vec3(0.0, r, 0.0);
  vec3 sunDir = vec3(sqrt(max(0.0, 1.0 - muSun * muSun)), muSun, 0.0);

  const int DIRS = 48;
  const int STEPS = 18;
  const float GOLDEN_ANGLE = 2.39996323;
  float isoPhase = 1.0 / (4.0 * ATMO_PI);
  vec3 L2nd = vec3(0.0);
  vec3 fMs = vec3(0.0);

  for (int j = 0; j < DIRS; j++) {
    float z = 1.0 - (float(j) + 0.5) * (2.0 / float(DIRS));
    float rad = sqrt(max(0.0, 1.0 - z * z));
    float phi = float(j) * GOLDEN_ANGLE;
    vec3 rd = vec3(rad * cos(phi), z, rad * sin(phi));

    vec2 tAtmo = atmoRaySphere(ro, rd, ATMO_RA);
    vec2 tPlanet = atmoRaySphere(ro, rd, ATMO_RE);
    bool hitGround = tPlanet.x > 0.0;
    float tEnd = hitGround ? tPlanet.x : tAtmo.y;
    float dt = tEnd / float(STEPS);

    vec3 trans = vec3(1.0);
    vec3 lum = vec3(0.0);
    vec3 fStep = vec3(0.0);
    for (int i = 0; i < STEPS; i++) {
      vec3 p = ro + rd * ((float(i) + 0.5) * dt);
      float rp = length(p);
      vec3 upP = p / rp;
      float h = max(rp - ATMO_RE, 0.0);
      vec3 sR = ATMO_RAYLEIGH_S * exp(-h / 8.0);
      float sM = ATMO_MIE_S * exp(-h / 1.2);
      vec3 ext = sR + vec3(ATMO_MIE_E * exp(-h / 1.2)) + ATMO_OZONE_A * max(0.0, 1.0 - abs(h - 25.0) / 15.0);
      vec3 scat = sR + vec3(sM);

      float muS = dot(upP, sunDir);
      float shadow = (atmoRaySphere(p, sunDir, ATMO_RE).x > 0.0) ? 0.0 : 1.0;
      vec3 tSun = sampleTransmittance(uTransmittanceLut, rp, muS);
      vec3 stepTrans = exp(-ext * dt);
      vec3 S = scat * isoPhase * tSun * shadow;
      lum += trans * ((S - S * stepTrans) / max(ext, vec3(1e-7)));
      fStep += trans * ((scat - scat * stepTrans) / max(ext, vec3(1e-7)));
      trans *= stepTrans;
    }
    if (hitGround) {
      vec3 upG = normalize(ro + rd * tEnd);
      float ndl = max(dot(upG, sunDir), 0.0);
      lum += trans * (ATMO_GROUND_ALBEDO / ATMO_PI) * sampleTransmittance(uTransmittanceLut, ATMO_RE, dot(upG, sunDir)) * ndl;
    }
    float dOmega = (4.0 * ATMO_PI) / float(DIRS);
    L2nd += lum * dOmega * isoPhase;
    fMs += fStep * dOmega * isoPhase;
  }
  fragColor = vec4(L2nd / max(vec3(1.0) - fMs, vec3(0.05)), 1.0);
}
"#
);

pub const SKYVIEW_FS: &str = concat!(
    "#version 300 es\nprecision highp float;\nin vec2 vUv;\n",
    "uniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n",
    "uniform float uCamAltKm;\nuniform float uSunZenithCos;\nuniform float uSunIntensity;\n",
    "out vec4 fragColor;\n",
    r#"
const float ATMO_RE = 6371.0;
const float ATMO_RA = 6471.0;
const float ATMO_PI = 3.14159265359;
const vec3 ATMO_RAYLEIGH_S = vec3(5.802e-3, 13.558e-3, 33.100e-3);
const float ATMO_MIE_S = 3.996e-3;
const float ATMO_MIE_E = 8.396e-3;
const vec3 ATMO_OZONE_A = vec3(0.650e-3, 1.881e-3, 0.085e-3);

vec2 atmoRaySphere(vec3 ro, vec3 rd, float r) {
  float tMid = -dot(ro, rd);
  vec3 q = ro + rd * tMid;
  float qLen = length(q);
  float diff = r - qLen;
  if (diff < 0.0) return vec2(-1.0);
  float halfChord = sqrt(diff * (r + qLen));
  return vec2(tMid - halfChord, tMid + halfChord);
}
float atmoPhaseR(float c) { return (3.0 / (16.0 * ATMO_PI)) * (1.0 + c * c); }
float atmoPhaseM(float c, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * ATMO_PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
vec3 sampleTransmittance(sampler2D tLut, float rKm, float mu) {
  float r = clamp(rKm, ATMO_RE, ATMO_RA);
  float H = sqrt(max(0.0, ATMO_RA * ATMO_RA - ATMO_RE * ATMO_RE));
  float rho = sqrt(max(0.0, r * r - ATMO_RE * ATMO_RE));
  float disc = max(0.0, r * r * (mu * mu - 1.0) + ATMO_RA * ATMO_RA);
  float d = max(0.0, -r * mu + sqrt(disc));
  return textureLod(tLut, vec2(clamp((d - (ATMO_RA - r)) / max(rho + H - (ATMO_RA - r), 1e-5), 0.0, 1.0), clamp(rho / max(H, 1e-5), 0.0, 1.0)), 0.0).rgb;
}
vec3 sampleMultiScatter(sampler2D msLut, float rKm, float muSun) {
  return textureLod(msLut, vec2(clamp(muSun * 0.5 + 0.5, 0.0, 1.0), clamp((rKm - ATMO_RE) / (ATMO_RA - ATMO_RE), 0.0, 1.0)), 0.0).rgb;
}

void main() {
  float azim = (vUv.x - 0.5) * 2.0 * ATMO_PI;
  float v = vUv.y * 2.0 - 1.0;
  float elev = sign(v) * v * v * (0.5 * ATMO_PI);
  float ce = cos(elev);
  vec3 rd = normalize(vec3(ce * cos(azim), sin(elev), ce * sin(azim)));
  vec3 ro = vec3(0.0, ATMO_RE + max(uCamAltKm, 0.002), 0.0);
  vec3 sunDir = vec3(sqrt(max(0.0, 1.0 - uSunZenithCos * uSunZenithCos)), uSunZenithCos, 0.0);

  vec2 tAtmo = atmoRaySphere(ro, rd, ATMO_RA);
  vec2 tPlanet = atmoRaySphere(ro, rd, ATMO_RE);
  float tEnd = (tPlanet.x > 0.0) ? min(tAtmo.y, tPlanet.x) : tAtmo.y;
  if (tEnd <= 0.0) { fragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }

  float cosT = dot(rd, sunDir);
  float phR = atmoPhaseR(cosT);
  float phM = atmoPhaseM(cosT, 0.78);
  vec3 lum = vec3(0.0);
  vec3 trans = vec3(1.0);
  float tPrev = 0.0;
  const int STEPS = 20;
  for (int i = 1; i <= STEPS; i++) {
    float s = float(i) / float(STEPS);
    float tCurr = tEnd * (0.28 * s + 0.72 * s * s);
    float dt = tCurr - tPrev;
    float tMid = 0.5 * (tPrev + tCurr);
    tPrev = tCurr;
    vec3 p = ro + rd * tMid;
    float r = length(p);
    vec3 upP = p / r;
    float h = max(r - ATMO_RE, 0.0);
    vec3 sR = ATMO_RAYLEIGH_S * exp(-h / 8.0);
    float sM = ATMO_MIE_S * exp(-h / 1.2);
    vec3 ext = sR + vec3(ATMO_MIE_E * exp(-h / 1.2)) + ATMO_OZONE_A * max(0.0, 1.0 - abs(h - 25.0) / 15.0);
    float muS = dot(upP, sunDir);
    float shadow = (atmoRaySphere(p, sunDir, ATMO_RE - 0.05).x > 0.0) ? 0.0 : 1.0;
    vec3 S = ((sR * phR + vec3(sM * phM)) * sampleTransmittance(uTransmittanceLut, r, muS) * shadow
            + (sR + vec3(sM)) * sampleMultiScatter(uMultiScatterLut, r, muS)) * uSunIntensity;
    vec3 stepTrans = exp(-ext * dt);
    lum += trans * ((S - S * stepTrans) / max(ext, vec3(1e-7)));
    trans *= stepTrans;
  }
  fragColor = vec4(max(lum, vec3(0.0)), 1.0);
}
"#
);

/// Splats of the Milky Way, at no distance at all: only the way one looks counts.
pub fn glow_vs() -> String {
    format!("#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{}", r#"
layout(location = 0) in vec4 aDir;    // w = width across
layout(location = 1) in vec4 aLong;   // w = how much it hides
layout(location = 2) in vec4 aColour;
uniform float uShow;
out vec2 vAt;
flat out vec4 vInk;
void main() {
  vAt = (vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0) * 2.7;
  vInk = vec4(aColour.rgb * uShow, aLong.w);
  vec3 across = normalize(cross(aDir.xyz, aLong.xyz)) * aDir.w;
  vec3 p = aDir.xyz + aLong.xyz * vAt.x + across * vAt.y;
  float w = dot(p, uCamFwdFov.xyz);
  gl_Position = dot(aDir.xyz, uCamFwdFov.xyz) < -0.2 ? vec4(2.0, 2.0, 0.0, 1.0)
    : vec4(dot(p, uCamRightAspect.xyz) / (uCamFwdFov.w * uCamRightAspect.w), dot(p, uCamUpPad.xyz) / uCamFwdFov.w, 0.0, w);
}
"#)
}

pub fn glow_fs() -> &'static str {
    r#"#version 300 es
precision highp float;
in vec2 vAt;
flat in vec4 vInk;
out vec4 fragColor;
void main() {
  float r = dot(vAt, vAt);
  if (r > 7.3) discard;
  fragColor = vInk * (exp(-0.5 * r) - 0.026);
}
"#
}

pub fn star_vs() -> String {
    format!("#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{}", r#"
layout(location = 0) in vec4 aStar;   // w = brightness, 1 for magnitude 0
layout(location = 1) in vec4 aColour; // w = phase
uniform vec2 uShow; // how much, and how much of that twinkles
out vec2 vAt;
flat out vec3 vInk;
flat out float vBig;
void main() {
  float px = uCamFwdFov.w * 2.0 / uProjParams.w;
  vBig = sqrt(aStar.w);
  float wide = 2.4 + 15.0 * min(vBig, 1.3);
  vAt = (vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0) * wide;
  // The air makes them flicker, the more the lower they stand
  float low = 1.0 - 0.75 * clamp(dot(aStar.xyz, uPlanetUpTime.xyz), 0.0, 1.0), t = uPlanetUpTime.w;
  float flick = 1.0 + 0.45 * uShow.y * low * sin(t * (5.0 + 6.0 * aColour.w) + aColour.w * 40.0) * sin(t * (2.3 + 3.0 * aColour.w) + aColour.w * 91.0);
  vInk = aColour.rgb * min(pow(aStar.w, 0.72) * 34.0, 22.0) * flick * uShow.x;
  vec3 p = vec3(dot(aStar.xyz, uCamRightAspect.xyz), dot(aStar.xyz, uCamUpPad.xyz), dot(aStar.xyz, uCamFwdFov.xyz));
  gl_Position = p.z < 0.05 ? vec4(2.0, 2.0, 0.0, 1.0)
    : vec4(p.x / (p.z * uCamFwdFov.w * uCamRightAspect.w) + vAt.x * 2.0 / (uProjParams.w * uCamRightAspect.w), p.y / (p.z * uCamFwdFov.w) + vAt.y * 2.0 / uProjParams.w, 0.0, 1.0);
}
"#)
}

pub fn star_fs() -> &'static str {
    r#"#version 300 es
precision highp float;
in vec2 vAt;
flat in vec3 vInk;
flat in float vBig;
out vec4 fragColor;
void main() {
  float r = dot(vAt, vAt), wide = 2.4 + 15.0 * min(vBig, 1.3), edge = 1.0 - smoothstep(0.55, 1.0, sqrt(r) / wide);
  // A sharp heart and a soft glow in its own colour
  float heart = exp(-r / (0.62 + 2.4 * vBig));
  float glow = 0.075 * vBig / (1.0 + r * 0.16);
  fragColor = vec4((mix(vInk, vec3(dot(vInk, vec3(0.333))), 0.35 * vBig) * heart + vInk * glow) * edge, 1.0);
}
"#
}

pub fn sky_stars_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nin vec2 vUv;\nuniform sampler2D uGlow;\nuniform float uGlowOn;\nout vec4 fragColor;\n{FRAME_UBO_GLSL}\n{}",
        r#"
float hash31(vec3 p) {
  p = fract(p * vec3(443.897, 441.423, 437.195));
  p += dot(p, p.yzx + 19.19);
  return fract((p.x + p.y) * p.z);
}

void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(
    uCamFwdFov.xyz
    + uCamRightAspect.xyz * (ndc.x * uCamFwdFov.w * uCamRightAspect.w)
    + uCamUpPad.xyz * (ndc.y * uCamFwdFov.w)
  );
  vec3 cell = floor(rd * 260.0);
  vec3 local = fract(rd * 260.0) - 0.5;
  float h = hash31(cell);
  vec3 col = vec3(0.0);
  if (uGlowOn > 0.5) col = texture(uGlow, vUv).rgb;
  else if (h > 0.992) {
    float d = length(local);
    float bright = smoothstep(0.32, 0.02, d) * pow((h - 0.992) / 0.008, 1.8) * 3.8;
    float tint = hash31(cell + 17.3);
    col += mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.88, 0.72), tint) * bright;
  }
  float sunCos = dot(rd, uSunDirInt.xyz);
  col += vec3(1.0, 0.96, 0.88) * smoothstep(0.99978, 0.99993, sunCos) * 42.0;
  fragColor = vec4(col, 1.0);
}
"#
    )
}

pub fn earth_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec3 aColor;\n\
         layout(location = 3) in vec4 aBiome;\n\
         layout(location = 4) in vec4 aFeature;\n\
         layout(location = 5) in vec4 aMorphPos;\n\
         layout(location = 6) in vec3 aMorphNorm;\n\
         layout(location = 7) in vec3 aMorphCol;\n\
         layout(location = 8) in vec4 aGround;\n\
         layout(location = 9) in vec4 aFlow;\n\
         {FRAME_UBO_GLSL}\n\
         uniform vec3 uTileRelCenter;\n\
         uniform float uTileScale;\n\
         uniform vec3 uTileMorph;\n\
         uniform vec3 uTileFine;\n\
         out vec3 vFine;\nout float vCoarse;\nout vec3 vWorld;\nout vec3 vNormal;\nout vec3 vColor;\nout vec4 vBiome;\nout vec4 vFeature;\nout vec4 vGround;\nout vec4 vFlow;\nout float vPxPerM;\n{}",
        r#"
void main() {
  // Per-vertex CDLOD radial morph + temporal birth slide:
  // m=1 -> exact parent triangle/normal/color/elev at outer tile edge, m=0 -> full child inside radial ring!
  vec3 childWorld = aPos * uTileScale + uTileRelCenter;
  float vDist = distance(uCamPosAlt.xyz, childWorld);
  float radialMorph = 1.0 - smoothstep(uTileMorph.y, uTileMorph.z, vDist);
  float effMorph = min(uTileMorph.x, radialMorph);
  float m = clamp(1.0 - effMorph, 0.0, 1.0);
  vCoarse = m;
  vec3 pos = aPos + aMorphPos.xyz * m;
  vec3 wPos = pos * uTileScale + uTileRelCenter;
  vWorld = wPos;
  // The same place from the next corner of a grid of 16 m: `vWorld` is too coarse for grains of sand
  vFine = pos * uTileScale + uTileFine;
  vNormal = normalize(aNormal + aMorphNorm * m);
  vColor = aColor + aMorphCol * m;
  vBiome = vec4(aBiome.x + aMorphPos.w * m, aBiome.yzw);
  vFeature = aFeature;
  vGround = aGround;
  vFlow = aFlow * vec4(vec3(6.35), 127.0 / 63.0);
  float dist = distance(uCamPosAlt.xyz, wPos);
  vPxPerM = dist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// `seamoon_core::crest` for each pixel: whatever change is made here has to be made there.
const CREST_GLSL: &str = r#"
uint crestHash(ivec3 p) {
  uvec3 q = uvec3(p) * uvec3(0x8da6b343u, 0xd8163841u, 0xcb1ab31fu);
  uint h = q.x ^ q.y ^ q.z;
  h = (h ^ (h >> 15)) * 0x2c1b3c6du;
  h = (h ^ (h >> 12)) * 0x297a2d39u;
  return h ^ (h >> 15);
}
vec3 crestRandom(uint h) { return vec3(float(h & 1023u), float((h >> 10) & 1023u), float((h >> 20) & 1023u)); }
vec4 crestWave(vec3 p) {
  vec3 i = floor(p), f = p - i, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0), du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  vec4 sum = vec4(0.0);
  for (int k = 0; k < 8; k++) {
    ivec3 o = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    vec3 e = vec3(o), g = crestRandom(crestHash(ivec3(i) + o)) / 511.5 - 1.0;
    vec3 w = mix(1.0 - u, u, e), dw = mix(-du, du, e);
    float v = dot(g, f - e), all = w.x * w.y * w.z;
    sum += vec4(all * v, vec3(dw.x * w.y * w.z, w.x * dw.y * w.z, w.x * w.y * dw.z) * v + all * g);
  }
  return sum;
}
vec2 crestFurrow(vec3 p, vec3 side) {
  vec3 i = floor(p), f = p - i, u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec2 sum = vec2(0.0);
  for (int k = 0; k < 8; k++) {
    ivec3 o = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    vec3 e = vec3(o), w = mix(1.0 - u, u, e), j = f - e + (crestRandom(crestHash(ivec3(i) + o)) / 1023.0 - 0.5) * 0.8;
    float a = dot(side, j) * 6.2831853;
    sum += w.x * w.y * w.z * vec2(cos(a), sin(a));
  }
  return sum / max(length(sum), 0.50);
}
// What the mesh leaves out, down to the width of a pixel (m): slope, and height (m)
vec4 crestDetail(vec3 up, float px) {
  const float R = 6371000.0;
  float shown = 0.0, rest = 0.0, wave = 19000.0, high = 1500.0;
  vec3 slope = vec3(0.0), extra = vec3(0.0), bend = vec3(0.0);
#define CREST_LEFT(w) ((1.0 - mix(smoothstep(2.0 * uMeshM, 4.5 * uMeshM, w), smoothstep(4.0 * uMeshM, 9.0 * uMeshM, w), vCoarse)) * smoothstep(1.5 * px, 4.0 * px, w))
  for (int k = 0; k < 2; k++) {
    vec4 v = crestWave(up * (R / wave) + bend + vec3(17.3, 5.1, 9.7) * float(k));
    float a = sqrt(v.x * v.x + 0.005), left = CREST_LEFT(wave);
    if (k == 0) rest = 1.0 - 2.0 * smoothstep(0.04, 0.34, a);
    shown += high * (0.52 - 2.0 * a) * left;
    vec3 g = v.yzw - up * dot(v.yzw, up), s = g * (-2.0 * high * v.x / a / wave);
    slope += s;
    extra += s * left;
    bend = g * 0.30;
    wave = 8500.0;
    high = 560.0;
  }
  // Seen from high up, gullies begin on gentler ground: walls that would stand there on foot cannot be made out
  float above = smoothstep(8.0, 40.0, uCamPosAlt.w), soft = mix(0.40, 0.12, above), deep = mix(0.095, 0.055, above);
  wave = 4800.0;
  for (int o = 0; o < 6; o++) {
    float left = CREST_LEFT(wave);
    if (wave < 1.5 * px) break;
    float steep = length(slope), fade = smoothstep(0.0, soft, steep);
    vec3 side = cross(slope, up) / max(steep, 1e-6);
    vec2 c = crestFurrow(up * (R / wave) + vec3(3.7, 11.9, 7.3) * float(o), side);
    float tall = wave * deep * pow(0.94, float(o));
    shown += tall * mix(rest, c.x, fade) * left;
    vec3 s = side * (-c.y * tall * fade * 6.2831853 / wave);
    slope += s * 0.55;
    extra += s * left;
    wave *= 0.5;
  }
  return vec4(extra, shown);
}
"#;

const SNOW_GLSL: &str = r#"
// Height above the line at which half of the ground is under snow (m); `terrain::snow_line`
float aboveSnowLine(float elev, float absLat, float moist) {
  return elev - 3400.0 + (pow(absLat, 1.35) * 1.1333333 + elev * (0.55 / 6000.0) - moist * 0.06) * 3000.0;
}
// How deep a foot or a tyre has pressed the ground, 0..1; below 0 where it is thrown up
float pressed(vec3 p, int map, float px) {
  vec4 a = uTread[map * 2], b = uTread[map * 2 + 1];
  vec2 uv = vec2(dot(a.xyz, p) + a.w, dot(b.xyz, p) + b.w);
  return (textureLod(uTreads, vec3(uv, float(map)), max(log2(px / (map == 0 ? 0.02 : 0.16)), 0.0)).r - uTread[4].y) * 1.335;
}
"#;

/// `far`: for tiles so far away that neither stones nor grains of sand nor the bed of a brook can be made out. Without them the
/// ground takes a third less time: with all of it together the card runs out of registers.
/// `far`: 0 for the ground nearby, 1 for tiles where nothing small is seen, 2 for those looked at from space, a hundred km off.
pub fn earth_fs(far: usize) -> String {
    let far = ["", "#define FAR_GROUND\n", "#define FAR_GROUND\n#define FROM_SPACE\n"][far];
    format!(
        "#version 300 es\n{far}precision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform sampler2D uSkyViewLut;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vColor;\nin vec4 vBiome;\nin vec4 vFeature;\nin vec4 vGround;\nin vec4 vFlow;\nin float vPxPerM;\nin float vCoarse;\nin vec3 vFine;\nuniform float uMeshM;\nuniform vec4 uTread[5];\nuniform highp sampler2DArray uTreads;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{PATCH_GLSL}\n{RIVER_WATER_GLSL}\n{DEEP_GLSL}\n{CREST_GLSL}\n{SNOW_GLSL}\n{}\n{}",
        town_shaders::either(town_shaders::PATTERN_GLSL, ""),
        r#"
// Painted plans of the nearest towns (`CityPlan::picture`): what is left of a town once its houses are too small
uniform highp sampler2DArray uTownMap;
uniform vec4 uTownPos[6];   // xyz = centre, w = 1 / edge length, 0 = unused layer
uniform vec4 uTownEast[6];  // w = fade-in
uniform vec4 uTownNorth[6];

// rgb = colour, a = night light (0..1); `w` = how much of it to show
vec4 townPlan(vec3 p, out float w) {
  vec3 px = dFdx(p), py = dFdy(p);
  w = 0.0;
  for (int i = 0; i < 6; i++) {
    vec3 r = p - uTownPos[i].xyz;
    float s = uTownPos[i].w;
    if (s <= 0.0 || dot(r, r) > 1e8) continue;
    vec3 e = uTownEast[i].xyz * s, n = uTownNorth[i].xyz * s;
    vec2 uv = vec2(dot(r, e), dot(r, n));
    if (max(abs(uv.x), abs(uv.y)) > 0.5) continue;
    vec4 t = textureGrad(uTownMap, vec3(uv + 0.5, float(i)), vec2(dot(px, e), dot(px, n)), vec2(dot(py, e), dot(py, n)));
    if (t.a < 0.02) continue;
    float built = smoothstep(0.0, 0.24, t.a);
    w = built * uTownEast[i].w;
    return vec4(t.rgb / max(built, 0.25), clamp((t.a - 0.25) / 0.75, 0.0, 1.0));
  }
  return vec4(0.0);
}

// Distances to the two nearest of scattered points, for crusts and cracks
// The lattice of the noise stands askew here, another way for every size: along the axes its cells show as rows of dots.
// The matrices are whole numbers, so all still repeats every 4096 m; a cell is a third wider than 1 / (scale of p)
const mat3 ASKEW_A = mat3(2.0, 2.0, -1.0, -1.0, 2.0, 2.0, 2.0, -1.0, 2.0);
const mat3 ASKEW_B = mat3(2.0, -1.0, 2.0, 2.0, 2.0, -1.0, -1.0, 2.0, 2.0);
vec4 askew(mat3 m, vec3 p, float period) {
  vec4 n = pNoise3Grad(m * p, period);
  return vec4(n.x, n.yzw * m * (1.0 / 3.0));
}

// Space broken into blocks: how the face of this one leans, and how far it is to the cleft; `away` points to that, `tone` is its own
vec4 broken(vec3 p, uint wrap, out vec3 away, out float tone) {
  vec3 c = floor(p - 0.5), f = p - c, r1 = vec3(9.0), r2 = vec3(9.0);
  uvec3 u = uvec3(ivec3(c));
  float d1 = 99.0, d2 = 99.0;
  uint own = 0u;
  for (int k = 0; k < 8; k++) {
    uvec3 o = uvec3(k & 1, (k >> 1) & 1, k >> 2), q = (u + o) & wrap;
    uint h = (q.x * 0x8da6b343u) ^ (q.y * 0xd8163841u) ^ (q.z * 0xcb1ab31fu);
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h ^= h >> 13;
    vec3 r = vec3(o) + 0.12 + vec3(h & 1023u, (h >> 10) & 1023u, (h >> 20) & 1023u) * (0.76 / 1023.0) - f;
    float d = dot(r, r);
    if (d < d1) { d2 = d1; r2 = r1; d1 = d; r1 = r; own = h; }
    else if (d < d2) { d2 = d; r2 = r; }
  }
  own *= 0x297a2d39u;
  own ^= own >> 14;
  away = normalize(r2 - r1 + 1e-5);
  tone = float(own >> 24) / 255.0;
  return vec4(vec3(own & 255u, (own >> 8) & 255u, (own >> 16) & 255u) / 255.0 - 0.5, dot(0.5 * (r1 + r2), away));
}

// The grain of sand that the eye meets at `p`, in sizes of a grain: which way it bulges and in `w` how deep it is in the gap to
// the next; `own` is its lot. As they lie in space and not on a plane, none is drawn out, and they are of many sizes
vec4 grains(vec3 p, uint wrap, out vec3 own) {
  vec3 c = floor(p - 0.5), f = p - c, near = vec3(0.0);
  uvec3 u = uvec3(ivec3(c));
  float d1 = 9.0, d2 = 9.0;
  uint lot = 0u;
  for (int k = 0; k < 8; k++) {
    uvec3 o = uvec3(k & 1, (k >> 1) & 1, k >> 2), q = (u + o) & wrap;
    uint h = (q.x * 0x8da6b343u) ^ (q.y * 0xd8163841u) ^ (q.z * 0xcb1ab31fu);
    h = (h ^ (h >> 15)) * 0x2c1b3c6du;
    h ^= h >> 13;
    vec3 way = f - (vec3(o) + 0.15 + vec3(h & 1023u, (h >> 10) & 1023u, (h >> 20) & 1023u) * (0.70 / 1023.0));
    float d = dot(way, way);
    if (d < d1) { d2 = d1; d1 = d; near = way; lot = h; } else d2 = min(d2, d);
  }
  lot *= 0x297a2d39u;
  lot ^= lot >> 14;
  own = vec3(lot & 255u, (lot >> 8) & 255u, (lot >> 16) & 255u) / 255.0;
  return vec4(near, 1.0 - smoothstep(0.0, 0.30, sqrt(d2) - sqrt(d1)));
}

// Sand from close by: what it does to the colour, and how it leans (added to `lean`). Grains of 4 mm, from farther off never less
// than two pixels wide, for what is finer than that only flickers. `px`: size of a pixel (m), `p`: `vFine`
vec3 sandGrain(vec3 p, float px, float wet, inout vec3 lean, out float glint) {
  float lod = max(log2(max(px, 1e-5) * 3.0 * 256.0), 0.0), k0 = floor(lod);
  vec3 tone = vec3(0.0);
  glint = 0.0;
  for (int i = 0; i < 2; i++) {
    float k = k0 + float(i), part = i == 0 ? 1.0 - (lod - k0) : lod - k0;
    // Coarser ones stand for many: they even out
    float much = part * 1.75 * exp2(-0.50 * k) * (1.0 - smoothstep(3.0, 5.0, k));
    if (much < 0.01) continue;
    float per = exp2(8.0 - k);
    vec3 own;
    vec4 g = grains(p * per, uint(per) * 16u - 1u, own);
    // Quartz and feldspar, honey-coloured ones, bits of shell, and a few dark ones
    vec3 c = own.x < 0.62 ? vec3(0.06, 0.05, 0.03) : own.x < 0.84 ? vec3(0.04, -0.09, -0.24) : own.x < 0.92 ? vec3(0.46, 0.46, 0.46) : vec3(-0.52, -0.50, -0.45);
    c += (own.y - 0.5) * 0.44 - 0.40 * g.w + 0.05;
    tone += c * much;
    lean -= (g.xyz * 0.75 + (own - 0.5) * 0.35) * much * (1.0 - 0.45 * wet);
    glint += step(0.93, own.z) * much * (1.0 - g.w);
  }
  return tone;
}

// Bare rock as it is seen on high walls: thin beds one over the other, each standing out a little over the one below, cut by
// joints along which they are shifted. In space, so that no wall draws it out. How high it stands (0..1) and its slope.
// `lie` is the height along the beds (m) and `rise` its slope; `w`: how much of the beds of 5 m, 1.2 m and 0.3 m is seen
vec4 cragged(vec3 p, vec3 bend, float lie, vec3 rise, vec3 w) {
  vec3 away; float tone;
  vec4 b = broken(ASKEW_A * (p + bend * 1.5) * (1.0 / 16.0), 255u, away, tone);
  float cleft = 1.0 - smoothstep(0.0, 0.045, b.w), shift = tone, h = 0.52 + 0.10 * (tone - 0.5) - 0.24 * cleft;
  vec3 g = (b.xyz * 0.42 - away * (0.55 * cleft)) * ASKEW_A * (1.0 / 3.0);
  if (w.y > 0.01) {
    b = broken(ASKEW_B * (p + bend * 0.5) * (1.0 / 4.0), 1023u, away, tone);
    // Only some of the joints are open, and none along its whole length
    cleft = (1.0 - smoothstep(0.0, 0.07, b.w)) * smoothstep(0.42, 0.62, tone) * smoothstep(-0.25, 0.2, bend.x + bend.y);
    g += (b.xyz * mix(0.10, 0.26, smoothstep(0.42, 0.62, tone)) - away * (0.45 * cleft)) * ASKEW_B * (w.y / 3.0);
    h += (0.04 * (tone - 0.5) - 0.17 * cleft) * w.y;
  }
  for (int i = 0; i < 3; i++) {
    float seen = i == 0 ? w.x : i == 1 ? w.y : w.z;
    if (seen < 0.01) continue;
    float thick = i == 0 ? 5.3 : i == 1 ? 1.27 : 0.31;
    float s = lie / thick + shift * (i == 0 ? 0.6 : 2.3), id = floor(s), f = s - id;
    float own = fract(sin(id * 12.9898 + float(i) * 4.1) * 43758.5453);
    // Not every bed stands out, and none of them as far as the next
    float out_ = (0.35 + 0.65 * own) * seen * (i == 2 ? 0.55 : 1.0);
    // From below: the dark gap under the ledge, its face, and the top that slopes back
    float gap = 1.0 - smoothstep(0.0, 0.16, f), back = smoothstep(0.62, 1.0, f);
    h += (0.10 * (own - 0.5) - 0.30 * gap + 0.05 * back) * out_;
    g += rise * ((0.55 * gap - 0.95 * back) * out_);
  }
  return vec4(clamp(h, 0.0, 1.0), g);
}

vec2 groundCells(vec2 p) {
  vec2 c = floor(p), f = p - c;
  float a = 9.0, b = 9.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 o = vec2(float(x), float(y)), q = c + o;
    vec2 j = fract(sin(vec2(dot(q, vec2(127.1, 311.7)), dot(q, vec2(269.5, 183.3)))) * 43758.5453);
    float d = length(o + 0.15 + 0.7 * j - f);
    if (d < a) { b = a; a = d; } else b = min(b, d);
  }
  return vec2(a, b);
}

// Rounded stones strewn over the ground: how high one stands where the eye meets it (0 between them), its tint, and which way
// it faces, level parts of a direction of length 1. They are solid: the eye's ray is followed into half-buried ellipsoids, so
// they hide each other and shift as one walks. `many`: the share of places that have one, `v` and `l`: towards the eye and
// the sun (the last number upwards), `dark`: how much of the sun they keep from the ground here
// `edge`: broken pieces with flat faces and corners, `at`: where the eye meets the stone
vec4 cobbles(vec2 p, float many, bool edge, vec3 v, vec3 l, out float dark, out vec3 at) {
  dark = 0.0;
  at = vec3(p, 0.0);
  vec2 c = floor(p), f = p - c;
  vec4 best = vec4(0.0);
  float top = -1.0;
  v.z = max(v.z, 0.42);
  l.z = max(l.z, 0.30);
  // As often as cannot be known beforehand: some compilers would write all 27 rounds out and take seconds longer
  int cells = many > 0.0 ? 9 : 0;
  for (int k = 0; k < cells; k++) {
    vec2 o = vec2(float(k % 3 - 1), float(k / 3 - 1)), q = c + o;
    // Whole numbers: the sine of such large ones would lay the stones in rows
    uvec2 u = uvec2(ivec2(q));
    uint w = (u.x * 0x8da6b343u) ^ (u.y * 0xd8163841u);
    w = (w ^ (w >> 15)) * 0x2c1b3c6du;
    w ^= w >> 13;
    float s = float((w * 0x297a2d39u) >> 16) / 65535.0;
    if (s > many) continue;
    vec3 j = vec3(w & 1023u, (w >> 10) & 1023u, (w >> 20) & 1023u) / 1023.0;
    float a = j.z * 6.2831853, r = 0.30 + 0.38 * fract(j.y * 91.7 + j.z);
    vec2 d = o + 0.1 + 0.8 * j.xy - f;
    float slim = edge ? 1.15 + 0.6 * j.x : 1.05 + 0.42 * j.x, ca = cos(a), sa = sin(a);
    vec2 e = vec2(d.x * ca + d.y * sa, (d.y * ca - d.x * sa) * slim) / r;
    float h = 0.0;
    vec2 lean = vec2(0.0);
    if (!edge) {
      // In a space where the stone is a ball of radius 1 whose middle lies a little above the ground
      float c0 = r * (0.52 + 0.28 * j.y);
      vec3 o3 = vec3(-e, -0.22);
      vec3 w = vec3(vec2(v.x * ca + v.y * sa, (v.y * ca - v.x * sa) * slim) / r, v.z / c0);
      float A = dot(w, w), B = dot(o3, w), C = dot(o3, o3) - 1.0, D = B * B - A * C;
      vec3 q3 = vec3(vec2(l.x * ca + l.y * sa, (l.y * ca - l.x * sa) * slim) / r, l.z / c0);
      float As = dot(q3, q3), Bs = dot(o3, q3), Ds = Bs * Bs - As * C;
      if (Ds > 0.0 && (sqrt(Ds) - Bs) > 0.0) dark = max(dark, smoothstep(0.0, 0.35, Ds / As));
      if (D <= 0.0) continue;
      float way = (sqrt(D) - B) / A;
      if (way <= 0.0 || way <= top) continue;
      top = way;
      at = vec3(p + v.xy * way, v.z * way);
      vec3 n = o3 + w * way;
      n = normalize(vec3(n.xy * vec2(1.0, slim) / r, n.z / c0));
      best = vec4(max(way * v.z, 0.01 * r) + 0.02, fract(j.y * 31.7 + j.x), n.x * ca - n.y * sa, n.x * sa + n.y * ca);
      continue;
    }
    if (edge) {
      vec2 q = abs(e);
      h = 1.0 - max(max(q.x * 0.92 + q.y * 0.42, q.y), dot(e, vec2(cos(a * 3.0), sin(a * 3.0))) * 1.25);
      lean = (vec2(fract(j.x * 17.3), fract(j.y * 23.9)) - 0.5) * 2.6;
    }
    if (h * r > best.x) best = vec4(h * r, fract(j.y * 31.7 + j.x), lean);
  }
  return best;
}

// Pebbles in drifts and a few large stones: their colour, and in `w` what is left of the ground's, so that
// `ground * w + rgb` is ground strewn with them. `drift` says where they gather, `fine` is a small noise, `px` the size
// of a pixel (m), `v` and `l` the ways to the eye and the sun, the last number upwards. Call it from one place only: each further one slows the
// whole ground down by a fifth, even where there are no stones
// `look` is another colour for them and how far they take it: splinters of the rock above, or fallen leaves
vec4 gravel(vec2 p, float many, float drift, float fine, float px, vec3 v, vec3 l, float mossy, vec4 look) {
  vec4 all = vec4(0.0, 0.0, 0.0, 1.0);
  bool broken = look.a > 0.8 && look.r > 0.28;
  float sunny = smoothstep(0.03, 0.20, l.z);
  int layers = px < 0.42 && many > 0.0 ? 3 : 0;
  for (int i = 0; i < layers; i++) {
    float size = i == 0 ? 15.0 : i == 1 ? 6.6 : broken ? 1.9 : 3.3;
    float seen = 1.0 - smoothstep(0.25, 0.8, px * size);
    if (seen <= 0.0) continue;
    float share = i == 0 ? 0.85 : i == 1 ? 0.15 + 0.85 * smoothstep(0.38, 0.62, drift) : 0.06 + 0.45 * smoothstep(0.52, 0.72, drift);
    float dark;
    vec3 at;
    vec4 s = cobbles(p * size + float(i) * 7.3 + 0.18 * sin(p.yx * size * 0.7), share * many, broken, v, l, dark, at);
    all *= vec4(vec3(1.0), 1.0 - 0.50 * dark * seen * sunny);
    if (s.x <= 0.0) continue;
    // Lit as something round, against level ground which the light after this is meant for
    vec3 n = vec3(s.zw, sqrt(max(1.0 - dot(s.zw, s.zw), 0.0)));
    // Uneven and speckled, of the same colours as the solid ones of `splat_things::shingle` that lie among them
    float t = 0.5;
    float close = broken ? 0.0 : 1.0 - smoothstep(0.03, 0.16, px * size);
    if (close > 0.0) {
      vec3 q = at * 3.1 + s.y * 91.0;
      vec4 a = pNoise3Grad(q, 4096.0), b = pNoise3Grad(q * 4.3 + 3.7, 16384.0);
      t += (0.75 * (a.x - 0.5) + 0.70 * (b.x - 0.5)) * close;
      vec3 g = (a.yzw * 0.30 + b.yzw * 0.26) * close;
      n = normalize(n - (g - n * dot(g, n)));
    }
    vec3 stone = s.y < 0.42 ? mix(vec3(0.185, 0.180, 0.170), vec3(0.385, 0.375, 0.350), t) : s.y < 0.68 ? mix(vec3(0.235, 0.195, 0.145), vec3(0.450, 0.390, 0.300), t)
      : s.y < 0.86 ? mix(vec3(0.085, 0.088, 0.092), vec3(0.200, 0.205, 0.210), t) : s.y < 0.94 ? mix(vec3(0.200, 0.115, 0.080), vec3(0.400, 0.255, 0.185), t) : mix(vec3(0.430, 0.415, 0.385), vec3(0.680, 0.665, 0.625), t);
    stone = mix(stone, look.rgb * (0.55 + 0.9 * fract(s.y * 7.3)), look.a);
    stone *= (0.80 + 0.35 * fract(s.y * 37.0)) * (0.88 + 0.24 * fine);
    if (broken) stone *= 1.0 + dot(s.zw, l.xy) * 0.55;
    else {
      // The eye meets them higher up than it would, see `cobbles`: they face it a little more. Their dark side has only the blue of the sky
      n = normalize(vec3(n.xy + v.xy * 0.45 * (1.0 - v.z), n.z));
      stone *= mix(vec3(0.45 + 0.60 * n.z), (max(dot(n, l), 0.0) + vec3(0.09, 0.125, 0.18) * (0.4 + 0.6 * n.z)) / (max(l.z, 0.12) + 0.13), (look.a > 0.001 ? 0.50 : 0.95) * sunny);
    }
    if (i == 2) stone = mix(stone, vec3(0.105, 0.120, 0.050), mossy * smoothstep(0.45, 0.65, fine));
    // Dark round its foot, where it lies on the others
    stone *= mix(0.45, 1.0, smoothstep(0.0, 0.13, s.x));
    float on = smoothstep(0.0, 0.07, s.x);
    all = all * mix(mix(0.55, 1.0, 1.0 - seen), 1.0 - seen, on) + vec4(stone * (seen * on), 0.0);
  }
  return all;
}

float tundraPolygons(float warm, float snow, float slope) {
  return smoothstep(0.20, 0.12, warm) * (1.0 - snow) * (1.0 - smoothstep(0.06, 0.14, slope));
}


// Towns at night from orbit: separate points of light, one at most per cell of `cell` km, the more of them the
// denser the country is settled. `r` is their radius and `px` the size of a pixel (km): smaller ones get dimmer.
float townDots(vec3 up, float cell, float r, float px, float settled) {
  vec3 q = up * (6371.0 / cell);
  vec3 c = floor(q - 0.5);
  float wide = max(r, px * 0.75), sum = 0.0;
  for (int i = 0; i < 8; i++) {
    vec3 o = c + vec3(float(i & 1), float((i >> 1) & 1), float(i >> 2));
    vec3 h = fract(sin(vec3(dot(o, vec3(127.1, 311.7, 74.7)), dot(o, vec3(269.5, 183.3, 246.1)), dot(o, vec3(113.5, 271.9, 124.6)))) * 43758.5453);
    float size = fract(h.x * 57.31 + h.y * 13.7);
    if (h.z > settled * 1.15) continue;
    // On the ground, wherever in the cell it is
    vec3 at = normalize(o + 0.2 + 0.6 * h.yzx) * (6371.0 / cell);
    float d = distance(at, q) * cell / (wide * (0.55 + 0.9 * size));
    sum += (0.25 + 0.75 * size * size) * exp(-d * d);
  }
  return sum * min(1.0, (r * r) / (px * px * 0.5625));
}

void main() {
  vec3 N0 = normalize(vNormal);
  vec3 N = N0;
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  float dist = distance(uCamPosAlt.xyz, vWorld);
  vec3 camUp = uPlanetUpTime.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 sunDir = uSunDirInt.xyz;
  float sunInt = uSunDirInt.w;
  float mobile = uOriginModMobile.w;
  float timeSec = uPlanetUpTime.w;

  vec3 roKm = (camAltKm > 50000.0)
    ? (normalize(vNormal) * ATMO_RE)
    : (camUp * (ATMO_RE + camAltKm) + (vWorld - uCamPosAlt.xyz) * 0.001);
  float rKm = length(roKm);
  vec3 up = roKm / max(rKm, 1e-4);

  float elev = vBiome.x;
  float slope = vBiome.y;
  float moist = vBiome.z;
  float absLat = clamp(abs(vBiome.w) / 1.5707963, 0.0, 1.0);
  // Mountains keep all their ridges and gullies, however coarse the mesh is far away
  float hollow = 0.0;
  float peaks = smoothstep(850.0, 2000.0, elev);
  if (peaks > 0.0 && uMeshM > 17.0 && camAltKm < 4000.0) {
    vec4 more = crestDetail(up, max(vPxPerM * 1.4, 1.0)) * peaks;
    N0 = normalize(N0 - more.xyz);
    N = N0;
    slope = max(slope, 0.0) * 0.6 + tan(acos(clamp(dot(N0, up), 0.2, 1.0))) * 0.4;
    elev = max(elev + more.w, 60.0);
    hollow = more.w;
  }
  // The eye has no measure of heights from space; relief is drawn stronger there, as on a good map
  float aloft = peaks * smoothstep(10.0, 60.0, camAltKm) * (1.0 - smoothstep(2500.0, 6000.0, camAltKm));
  if (aloft > 0.0) {
    N0 = normalize(N0 + (N0 - up * dot(N0, up)) * 1.5 * aloft);
    N = N0;
  }
  // Per-pixel smooth distance fade for tile-level feature & close-up biome overlays so adjacent
  // orbital LOD levels (e.g. L6 next to L7 at 500 km alt) NEVER show a rectangular block boundary!
  float featDistW = 1.0 - smoothstep(55000.0, 135000.0, dist);
  float riverW  = vFeature.x * featDistW;
  // Close by, the water stands where it has been worked out to stand
  vec2 patchUv;
#ifdef FROM_SPACE
  const float patchW0 = 0.0;
#else
  float patchW0 = (camAltKm < 7.0 && elev > -1.0) ? patchShare(vWorld, patchUv) : 0.0;
#endif
  float patchW = patchW0;
  float seaSide = 0.0;
  vec4 nearWater = vec4(0.0), current = vFlow;
  if (patchW > 0.0) {
    nearWater = texture(uPatchWater, patchUv);
    vec4 st = texture(uPatchState, patchUv);
    seaSide = st.w * patchW;
    patchW *= 1.0 - st.w;
    current.xyz = mix(current.xyz, uPatch[0].xyz * st.y + uPatch[1].xyz * st.z, patchW);
  }
  float canyonW = max(vFeature.y, 0.0) * featDistW;
  float urbanPlanetary = vFeature.z; // Continuous planetary 2D city master map across L0..L16!
  float urbanW  = urbanPlanetary * featDistW;
  float forestW = vFeature.w * featDistW;
  vec4 cover = vGround * featDistW;
  float warm = 1.0 - pow(absLat, 1.35) * 1.13 - max(elev, 0.0) * 1.5e-4;
  vec3 lava = vec3(0.0);

  float planW = 0.0;
#ifdef FROM_SPACE
  const vec4 plan = vec4(0.0);
#else
  vec4 plan = (dist > 450.0 && camAltKm < 60.0 && elev > 0.0) ? townPlan(vWorld, planW) : vec4(0.0);
#endif
  float farW = smoothstep(500.0, 1400.0, dist);

  // Precision-safe 4096m-periodic Earth surface coordinates + anisotropic max-axis grazing anti-aliasing!
  vec3 detailP = vWorld + uOriginModMobile.xyz;
  float ndvEarth = max(dot(N0, V), 0.0);
  float pxMin = min(length(dFdx(detailP)), length(dFdy(detailP)));
  float pxMax = max(length(dFdx(detailP)), length(dFdy(detailP)));
  float grazeEarth = 1.0 - smoothstep(0.06, 0.36, ndvEarth);
  float pxM   = max(mix(mix(pxMin * 1.30, pxMax * 0.68, 0.50), pxMax * 1.10, grazeEarth), 1e-4);

  // 6 exact-integer 4096m-periodic octaves: 64m -> 16m -> 4m -> 1.0m -> 0.25m -> 0.0625m (6.25 cm!)
#ifdef FROM_SPACE
  const float w64 = 0.0, w16 = 0.0, w4 = 0.0, w1 = 0.0, w025 = 0.0, w006 = 0.0;
  const vec4 n64 = vec4(0.5, 0.0, 0.0, 0.0), n16 = n64, n4 = n64, n1 = n64;
#else
  float w64  = (1.0 - smoothstep(14000.0, 95000.0, dist)) * smoothstep(42.0, 12.0, pxM);
  float w16  = (1.0 - smoothstep(3200.0, 24000.0, dist))  * smoothstep(12.0,  3.0, pxM);
  float w4   = (1.0 - smoothstep(550.0, 4200.0, dist))    * smoothstep(3.2,   0.7, pxM);
  float w1   = (1.0 - smoothstep(120.0, mobile > 0.5 ? 450.0 : 1050.0, dist)) * smoothstep(1.0, 0.22, pxM);
  float w025 = (1.0 - smoothstep(22.0,  mobile > 0.5 ? 110.0 : 240.0, dist))  * smoothstep(0.32, 0.08, pxM);
  float w006 = (1.0 - smoothstep(5.0,   mobile > 0.5 ? 24.0  : 52.0, dist))   * smoothstep(0.085, 0.018, pxM);

  vec4 n64  = (w64  > 0.002) ? pNoise3Grad(detailP * (1.0 / 64.0),   64.0)    : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n16  = (w16  > 0.002) ? pNoise3Grad(detailP * (1.0 / 16.0),   256.0)   : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n4   = (w4   > 0.002) ? askew(ASKEW_A, detailP * (1.0 / 16.0), 256.0)  : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n1   = (w1   > 0.002) ? askew(ASKEW_B, detailP * (1.0 / 4.0),  1024.0)  : vec4(0.5, 0.0, 0.0, 0.0);
#endif
#ifdef FAR_GROUND
  const vec4 n025 = vec4(0.5, 0.0, 0.0, 0.0), n006 = n025;
  const float g002 = 0.0;
#else
  vec4 n025 = (w025 > 0.002) ? askew(ASKEW_A, detailP,              4096.0)  : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n006 = (w006 > 0.002) ? askew(ASKEW_B, detailP * 4.0,        16384.0) : vec4(0.5, 0.0, 0.0, 0.0);
  // Crisp 2cm blade/sand micro-grain right beneath buggy wheels & low hovers
  float w002 = (1.0 - smoothstep(1.5, mobile > 0.5 ? 7.0 : 16.0, dist)) * smoothstep(0.025, 0.006, pxM);
  float g002 = (w002 > 0.002) ? (pNoise3Grad(vFine * 48.0, 768.0).x - 0.5) * w002 : 0.0;
#endif

  vec3 east = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up));
  vec3 north = cross(up, east);
  vec2 surfXY = vec2(dot(detailP, east), dot(detailP, north));

  // Stones of beaches, of the banks of rivers and of their beds, all in one go. The bed is seen where the bent ray meets it,
  // so they move under the surface as they do in a real brook; at its edge they carry on over the waterline
  float deep = mix(0.05 + 3.0 * smoothstep(0.36, 0.95, riverW + (n4.x - 0.5) * 0.10 * w4), nearWater.w, patchW);
  float rEdge = riverW + (n16.x - 0.5) * 0.14 * w16 + (n4.x - 0.5) * 0.14 * w4 + (n1.x - 0.5) * 0.08 * w1;
  float wetBed = mix(smoothstep(0.34, 0.56, rEdge), smoothstep(0.015, 0.075, nearWater.w), patchW);
  float bedW = elev > -4.0 && wetBed > 0.005 ? w025 * (1.0 - smoothstep(1.5, 4.0, deep)) : 0.0;
  float banked = smoothstep(0.16, 0.21, rEdge);
  // Bars of stones that the river has left, and all of its bed
  float gritty = max(0.62 + 0.38 * smoothstep(0.38, 0.54, n16.x * 0.8 + n4.x * 0.2), wetBed);
  // Most shores are of sand, with a pebble here and there; one in six or so, for some hundred metres, is of shingle
  float strand = 0.0, pebbly = 0.0;
  if (elev < 14.0 && w4 > 0.0) {
    strand = smoothstep(0.62, 0.68, pNoise3Grad(detailP * (1.0 / 512.0), 8.0).x + (n64.x - 0.5) * 0.10);
    if (strand > 0.0) strand *= smoothstep(0.40, 0.54, n64.x * 0.62 + n4.x * 0.38 + 0.10 * smoothstep(2.6, 0.7, elev)) * w4;
    pebbly = 0.04 * smoothstep(0.57, 0.72, n16.x) * w4 * step(-2.5, elev) * (1.0 - clamp(cover.y + cover.z + cover.w, 0.0, 1.0));
  }
  // Gravel beside rivers, torn at its edge, with tongues of green in it
  float bankW = elev > 0.3 && vFeature.y < 0.0 ? smoothstep(0.24, 0.50, -vFeature.y * featDistW + (n16.x - 0.5) * 0.55 * w16 + (n4.x - 0.5) * 0.35 * w4) : 0.0;
  strand = max(strand, bankW * w4);
  pebbly = max(pebbly, smoothstep(0.0, 0.7, strand));
  // How well things grow, from 1 in the valleys to 0 below the lasting snow: up there the ground is bare rock and splinters
  float overSnow = aboveSnowLine(elev, absLat, moist);
  float grows = elev > 0.0 ? 1.0 - smoothstep(-430.0, -90.0, overSnow + (n64.x - 0.5) * 260.0 * w64 + (n16.x - 0.5) * 160.0 * w16 + slope * 130.0) : 1.0;
  // Where the wind heaps up sand it has buried all stones, long before the dunes are at their highest
  float drifted = smoothstep(0.03, 0.28, cover.x);
  float arid = max(1.0 - smoothstep(-0.22, 0.0, moist), clamp(cover.z + cover.w, 0.0, 1.0)) * (1.0 - drifted);
  float strewn = 0.0;
  vec4 look = vec4(0.0);
  if (elev > 9.0 && w4 > 0.05 && mobile < 0.5) {
    float open = (1.0 - vFeature.z) * (1.0 - bankW);
    strewn = max(max((1.0 - grows), 0.42 * arid * smoothstep(0.52, 0.66, n64.x * 0.6 + n16.x * 0.4)), max(0.62 * forestW * (1.0 - cover.y), (0.10 + 0.14 * (1.0 - smoothstep(0.14, 0.30, warm))) * (1.0 - arid))) * (1.0 - drifted) * open * w1 * smoothstep(0.02, 0.30, w025);
    // On walls only the clefts hold any, and those far off are not seen
    strewn *= 1.0 - smoothstep(0.55, 0.85, slope) * (1.0 - w025 * w006);
    // Nor does any scree lie on a beach
    strewn *= smoothstep(3.0, 9.0, elev + (n16.x - 0.5) * 3.0);
    if (strewn < 0.04) strewn = 0.0;
    look = mix(vec4(0.44, 0.30, 0.19, 0.85 * arid), vec4(0.215, 0.130, 0.060, 0.93), forestW * grows);
    look = mix(look, vec4(0.265, 0.257, 0.240, 0.88), 1.0 - grows);
  }
  vec4 stones = vec4(0.0, 0.0, 0.0, 1.0);
#ifndef FAR_GROUND
  vec3 stoneP = detailP;
  float drift = n4.x, fine = n025.x;
  if (bedW > 0.01) {
    float down = max(deep, 0.0);
    vec2 sway = (texture(uRipple, surfXY / 5.3 + timeSec * vec2(0.03, -0.045)).xy - 0.5) * 0.55;
    vec3 bent = refract(-V, up, 0.75);
    stoneP += (bent * (down / max(-dot(bent, up), 0.5)) + (east * sway.x + north * sway.y) * min(down, 1.2)) * smoothstep(0.0, 0.3, wetBed);
    drift = askew(ASKEW_A, stoneP * (1.0 / 16.0), 256.0).x;
    fine = askew(ASKEW_A, stoneP, 4096.0).x;
  }
  if (w4 > 0.05 && pxM < 0.42 && elev > -4.0 && max(max(bedW, banked), max(pebbly, strewn)) > 0.01) {
    stones = gravel(vec2(dot(stoneP, east), dot(stoneP, north)), max(max(banked * gritty, pebbly), strewn), drift, fine, pxM,
      vec3(dot(V, east), dot(V, north), dot(V, up)), vec3(dot(sunDir, east), dot(sunDir, north), dot(sunDir, up)), 0.12 * banked, look * step(max(max(bedW, banked), pebbly), 0.01));
  }
#endif

  vec3 albedo = vColor;
  float rough = 0.86;
  float microSparkle = 0.0;
  float sandy = 0.0;
  float normalGain = 1.0;
  float vegW = 0.0;
  float meadowW = 0.0;
  float meadowGust = 0.0;
  float surfAo = 1.0;
  vec4 crag = vec4(0.5, 0.0, 0.0, 0.0);
  float cragW = 0.0;
  float snowOut = 0.0, softW = 0.0, treadSun = 1.0;
  vec3 snowRelief = vec3(0.0);

  // Orbital views: fractal coastline + per-pixel biomes (coarse LOD vertices alone give polygonal, washed-out continents)
  float orbW = smoothstep(90.0, 420.0, camAltKm);
  if (orbW > 0.001) {
    vec3 oq = kOctRot * up;
    float o1 = pNoise3Grad(oq * 26.0, 128.0).x - 0.5;
    float o2 = pNoise3Grad(kOctRot * oq * 61.0, 256.0).x - 0.5;
    float o3 = pNoise3Grad(oq * 148.0, 512.0).x - 0.5;
    float o4 = pNoise3Grad(kOctRot * oq * 350.0, 1024.0).x - 0.5;
    float oFbm = o1 * 0.48 + o2 * 0.27 + o3 * 0.16 + o4 * 0.09;
    elev += oFbm * 1500.0 * orbW * (1.0 - smoothstep(500.0, 2200.0, abs(elev)));

    float dry = smoothstep(0.10, -0.16, moist + oFbm * 0.45);
    float wet = smoothstep(0.02, 0.30, moist + oFbm * 0.45);
    vec3 oLand = mix(vec3(0.150, 0.165, 0.070), vec3(0.420, 0.285, 0.150), dry);
    oLand = mix(oLand, vec3(0.040, 0.088, 0.030), wet);
    oLand = mix(oLand, vec3(0.200, 0.190, 0.150), smoothstep(0.56, 0.74, absLat + oFbm * 0.10));
    oLand = mix(oLand, vec3(0.300, 0.250, 0.200), smoothstep(700.0, 2300.0, elev) * 0.60);
    albedo = mix(albedo, oLand * (1.0 + (o3 + o4) * 0.55), orbW * 0.88);
  }

  bool isOrbitalOcean = (elev <= 0.0) && (camAltKm > 80.0);
  if (isOrbitalOcean) {
    // Rich NASA Blue Marble orbital ocean color & smooth specular sun-glint (ZERO sea-mesh grid!)
    // Only the shallows by the coasts stand out: the troughs of the open sea would look like a maze
    float depthT = 0.88 * (1.0 - exp(elev / 300.0)) + 0.12 * clamp(-elev / 3200.0, 0.0, 1.0);
    albedo = mix(vec3(0.014, 0.115, 0.210), vec3(0.003, 0.022, 0.072), depthT);
    rough = 0.22;
    N = up;
    normalGain = 0.0;
  } else if (elev <= 0.0) {
    // Detailed shallow seabed: rippled coastal sand & rocky reef patches
    // What the waves lay bare is the sand of the beach
    albedo = mix(albedo, vec3(0.33, 0.29, 0.21), smoothstep(-3.0, -0.8, elev) * (1.0 - smoothstep(1500.0, 4000.0, dist)));
    float ripple = 0.5 + 0.5 * sin(surfXY.x * 1.9 + surfXY.y * 0.7 + n4.x * 4.5);
    float grit = (n16.x - 0.5) * 0.24 * w16 + (n4.x - 0.5) * 0.20 * w4 + (ripple - 0.5) * 0.14 * w4
               + (n1.x - 0.5) * 0.18 * w1;
    albedo *= clamp(1.0 + grit, 0.58, 1.42);
    normalGain = mix(0.72, 0.95, smoothstep(-0.3, -1.2, elev));
#ifndef FAR_GROUND
    // It looks no other than the beach above it
    sandy = smoothstep(-2.6, -0.9, elev) * (1.0 - clamp(cover.x + cover.y + cover.z + cover.w, 0.0, 1.0)) * step(mobile, 0.5);
    albedo *= 1.0 - 0.4 * smoothstep(0.0, 0.35, strand) * sandy;
    albedo = mix(albedo, albedo * stones.w + stones.rgb * 0.62, sandy);
#endif
    vec4 bed = cover * w16;
    if (max(max(bed.x, bed.y), max(bed.z, bed.w)) > 0.01) {
      // Encrusted limestone in purples and ochres; meadows; black chimneys' ash with sulphur; bare rock under kelp
      vec3 crust = mix(vec3(0.42, 0.26, 0.34), vec3(0.50, 0.42, 0.20), smoothstep(0.35, 0.65, n4.x));
      crust = mix(crust, vec3(0.20, 0.34, 0.30), smoothstep(0.55, 0.75, n16.x));
      albedo = mix(albedo, crust * (0.65 + 0.7 * n1.x), bed.x * smoothstep(0.30, 0.52, n16.x * 0.5 + n4.x * 0.5) * 0.85);
      albedo = mix(albedo, vec3(0.10, 0.20, 0.07) * (0.6 + 0.8 * n1.x), bed.y * 0.7);
      albedo = mix(albedo, mix(vec3(0.05, 0.05, 0.055), vec3(0.62, 0.40, 0.08), smoothstep(0.60, 0.82, n4.x)), clamp(bed.z * 2.0, 0.0, 1.0) * 0.9);
      albedo = mix(albedo, vec3(0.19, 0.16, 0.11) * (0.5 + n4.x), bed.w * 0.75);
      normalGain = 1.5;
    }
  } else {
    // ---- Biome-specific procedural surface textures (faded cleanly into morphed vColor at orbital distances!) ----
    float detailBiomeW = 1.0 - smoothstep(70000.0, 175000.0, dist);
    // Snow lies where it is high or cold enough and not too steep; at its edge it keeps to the hollows and breaks up into patches
    float cold = max(smoothstep(-260.0, 300.0, aboveSnowLine(elev, absLat, moist) + (hollow * 1.6 - 120.0) * aloft + (n64.x - 0.5) * 300.0 * w64), smoothstep(0.10, 0.02, warm));
    // Rock looks through in streaks down the steep faces
    float streak = 0.5;
    if (slope > 0.35 && w16 > 0.01 && cold > 0.01) {
      streak = pNoise3Grad((detailP - up * dot(detailP, up) * 0.88) / 6.0 + n16.yzw * 0.30, 4096.0).x;
    }
    float holds = 1.0 - smoothstep(0.58, 1.12, slope + (streak - 0.5) * 0.75 * w16 + (n16.x - 0.5) * 0.45 * w16 + (n4.x - 0.5) * 0.40 * w4 + (n1.x - 0.5) * 0.18 * w1);
    float snowIn = cold * holds;
    float patchy = (n16.x - 0.5) * 0.55 * w16 + (n4.x - 0.5) * 0.40 * w4 + (n1.x - 0.5) * 0.16 * w1 + (n025.x - 0.5) * 0.06 * w025;
    float snowW = snowIn > 0.02 ? smoothstep(mix(0.28, 0.40, w4), mix(0.66, 0.54, w4), snowIn + patchy * (1.0 - smoothstep(0.75, 1.0, snowIn) * 0.6)) : 0.0;
    snowW *= 1.0 - 0.7 * urbanW;
    // Hectare- to km-scale variation (4096m-periodic) so plains read as terrain rather than one flat tint
    float wKm = 1.0 - smoothstep(30000.0, 90000.0, dist);
    vec4 nKmA = (wKm > 0.002) ? pNoise3Grad(detailP * (1.0 / 1024.0), 4.0) : vec4(0.5, 0.0, 0.0, 0.0);
    vec4 nKmB = (wKm > 0.002) ? pNoise3Grad(detailP * (1.0 / 256.0) + nKmA.yzw * 0.5, 16.0) : vec4(0.5, 0.0, 0.0, 0.0);
    float kmVar = ((nKmA.x - 0.5) * 1.1 + (nKmB.x - 0.5) * 0.9) * wKm;

    float beachW = (1.0 - smoothstep(3.0, 9.0, elev + kmVar * 6.0 + (n16.x - 0.5) * 3.0))
                 * (1.0 - smoothstep(0.24, 0.46, slope)) * (1.0 - urbanW) * detailBiomeW;
    float hotDry = clamp(cover.x + cover.z + cover.w, 0.0, 1.0);
    float desertW = max(1.0 - smoothstep(-0.22, 0.02, moist), hotDry) * (1.0 - snowW) * (1.0 - beachW)
                  * (1.0 - forestW) * (1.0 - urbanW) * detailBiomeW;
    float cliffW = max(canyonW, smoothstep(0.24, 0.56, slope) * detailBiomeW * (1.0 - drifted) * (1.0 - beachW)) * (1.0 - urbanW * 0.6);

    // Coastal plains behind the beach: the vertex palette stays sand-coloured up to 40 m, so vegetate it here
    float coastVeg = (1.0 - beachW) * (1.0 - smoothstep(28.0, 64.0, elev)) * (1.0 - smoothstep(0.16, 0.34, slope))
                   * smoothstep(-0.16, 0.06, moist) * (1.0 - urbanW) * detailBiomeW;
    vec3 coastCol = mix(vec3(0.270, 0.262, 0.118), vec3(0.105, 0.190, 0.058),
                        clamp(0.42 + moist * 0.9 + kmVar * 1.5, 0.0, 1.0));
    albedo = mix(albedo, coastCol, coastVeg * 0.88);
    albedo *= mix(vec3(1.0), clamp(vec3(1.0) + kmVar * vec3(0.46, 0.26, 0.40), 0.62, 1.45), 1.0 - snowW);

    softW = 0.45 * max(beachW, drifted);

#ifndef FAR_GROUND
    sandy = max(beachW * (1.0 - clamp(cover.y + cover.z + cover.w, 0.0, 1.0)), drifted) * step(mobile, 0.5);
    g002 *= 1.0 - sandy;
#endif
    // 1. Broad natural land mottling + crisp multi-scale micro-grain
    float macroVar = (n64.x - 0.5) * 0.22 * w64 + (n16.x - 0.5) * 0.18 * w16;
    float microVar = (n4.x - 0.5) * 0.18 * w4 + (n1.x - 0.5) * 0.20 * w1
                   + (n025.x - 0.5) * 0.24 * w025 + (n006.x - 0.5) * 0.34 * w006 + g002 * 0.42;
    // Sand is made of grains, not of spots
    microVar *= 1.0 - 0.75 * sandy * w025;

    // 2. Grasslands / Meadows: multi-scale vegetation patches, wildflowers, shrubs & Ghost-of-Tsushima wind waves!
    float grassMask = grows * (1.0 - bankW) * (1.0 - snowW) * (1.0 - beachW) * (1.0 - desertW) * (1.0 - cliffW) * (1.0 - urbanW);
    vegW = grassMask * detailBiomeW;
    meadowW = grassMask * (1.0 - forestW) * detailBiomeW;
    surfAo = mix(1.0, 0.56, forestW) * mix(1.0, 0.78, smoothstep(0.24, 0.65, slope));
    if (grassMask > 0.02 && w64 > 0.005) {
      vec3 lushGrass  = vec3(0.098, 0.238, 0.068);
      vec3 dryGrass   = vec3(0.218, 0.272, 0.106);
      vec3 alpineMoss = vec3(0.115, 0.165, 0.064);
      vec3 bladeTip   = vec3(0.245, 0.365, 0.108);
      vec3 soilSpeck  = vec3(0.165, 0.138, 0.092);
      // Golden savanna, dark rainforest floor, rust and olive tundra
      float savannaW = smoothstep(0.57, 0.68, warm) * (1.0 - smoothstep(0.03, 0.14, moist));
      float jungleW = smoothstep(0.66, 0.78, warm) * smoothstep(0.02, 0.14, moist);
      float tundraW = smoothstep(0.24, 0.12, warm);
      lushGrass = mix(mix(lushGrass, vec3(0.300, 0.270, 0.085), savannaW), vec3(0.055, 0.165, 0.038), jungleW);
      dryGrass  = mix(mix(dryGrass, vec3(0.470, 0.355, 0.140), savannaW), vec3(0.110, 0.200, 0.055), jungleW);
      bladeTip  = mix(bladeTip, vec3(0.560, 0.440, 0.180), savannaW);
      vec3 heath = mix(vec3(0.215, 0.165, 0.085), vec3(0.260, 0.105, 0.060), smoothstep(0.45, 0.75, n16.x));
      lushGrass = mix(lushGrass, heath * vec3(0.72, 1.0, 0.8), tundraW);
      dryGrass  = mix(dryGrass, heath, tundraW);
      float tuft = smoothstep(0.24, 0.76, n4.x * 0.50 + n1.x * 0.32 + n025.x * 0.18);
      float blade = smoothstep(0.42, 0.78, n006.x + g002 * 0.55);
      // Multi-scale ecological patches (emerald hollows, warm fescue ridges, mossy slopes & wildflower glades)
      float pLarge = (n64.x - 0.5) * 2.0 * w64;
      float pSmall = (n16.x - 0.5) * 2.0 * w16;
      vec3 grassTex = mix(dryGrass, lushGrass, clamp(moist * 1.10 + 0.40 + pSmall * 0.28 + pLarge * 0.26, 0.0, 1.0));
      float heatherW = smoothstep(0.54, 0.86, n64.x * 0.55 + (1.0 - n16.x) * 0.45) * smoothstep(140.0, 620.0, elev);
      grassTex = mix(grassTex, alpineMoss, heatherW * 0.42);
      grassTex *= clamp(1.0 + 0.20 * pLarge + 0.15 * pSmall, 0.70, 1.34);
      // Subtle wildflower meadow clusters (buttercups, daisies & clover in moist open meadows)
      if (meadowW > 0.05 && elev < 900.0 && w16 > 0.02) {
        float flPatch = smoothstep(0.62, 0.86, n16.x * 0.65 + n4.x * 0.35) * smoothstep(0.05, 0.38, moist);
        float flHue = nVal2(surfXY * 0.015 + vec2(17.3, 4.9));
        vec3 flCol = mix(vec3(0.68, 0.58, 0.14), vec3(0.76, 0.75, 0.70), smoothstep(0.25, 0.70, flHue));
        flCol = mix(flCol, vec3(0.56, 0.38, 0.58), 0.45 * smoothstep(0.72, 0.95, flHue));
        float flSpark = smoothstep(0.52, 0.85, n1.x) * (0.45 + 0.55 * w1);
        grassTex = mix(grassTex, flCol, 0.24 * flPatch * (0.45 + 0.55 * flSpark) * meadowW * w16);
      }
      // Forest-edge shrubs & alpine dwarf brush
      float shrubEdge = smoothstep(0.02, 0.16, forestW) * (1.0 - smoothstep(0.42, 0.82, forestW))
                      + 0.28 * smoothstep(260.0, 850.0, elev) * (1.0 - forestW);
      float shrubs = shrubEdge * smoothstep(0.52, 0.78, n4.x * 0.6 + n16.x * 0.4) * w16;
      grassTex = mix(grassTex, vec3(0.095, 0.145, 0.045), 0.68 * shrubs);

      grassTex = mix(soilSpeck, grassTex, 0.62 + 0.38 * tuft);
      grassTex = mix(grassTex, bladeTip, blade * 0.36 * w006);
      grassTex *= clamp(1.0 + (n025.x - 0.5) * 0.26 * w025 + (n006.x - 0.5) * 0.36 * w006 + g002 * 0.46, 0.58, 1.48);
      // Its colour carries on where its blades cannot be told apart: grass must not end at a line
      albedo = mix(albedo, grassTex, grassMask * max(0.46 * w16 + 0.34 * w4, 0.78 * w64));

      // Distant grass canopy optics: darker bases from above, yellower sunlit tips at grazing angles + flowing wind waves!
      float grazing = 1.0 - clamp(dot(N0, V), 0.0, 1.0);
      meadowGust = (meadowW > 0.02 && w64 > 0.01) ? evalWindGust(surfXY, timeSec) * meadowW * w64 : 0.0;
      float canopyBright = mix(0.84, 1.13, smoothstep(0.28, 0.94, grazing)) * (1.0 + 0.24 * meadowGust);
      albedo *= mix(1.0, canopyBright, meadowW * w64);
      albedo = mix(albedo, albedo * vec3(1.06, 1.04, 0.84) + vec3(0.004, 0.004, 0.0), meadowW * smoothstep(0.48, 0.95, grazing) * w64);
    }

    // 3. Farmland patches with fine plowed crop furrows
    float fieldMask = smoothstep(12.0, 40.0, elev) * (1.0 - smoothstep(260.0, 520.0, elev))
                    * (1.0 - smoothstep(0.06, 0.16, slope)) * (1.0 - forestW) * (1.0 - urbanW) * (1.0 - desertW)
                    * (1.0 - cover.y) * smoothstep(0.18, 0.30, warm) * (1.0 - smoothstep(0.70, 0.80, warm));
    if (fieldMask > 0.02 && w64 > 0.01) {
      vec2 fuv = surfXY * (1.0 / 320.0);
      float fid = pHash3(vec3(floor(fuv), 7.0));
      vec3 crop = mix(vec3(0.22, 0.33, 0.12), vec3(0.44, 0.38, 0.18), fid);
      float axis = (fid > 0.5) ? surfXY.x : surfXY.y;
      float furrow = 0.5 + 0.5 * sin(axis * 1.85 + n4.x * 1.4);
      crop *= 1.0 + (furrow - 0.5) * 0.24 * w4 + (n1.x - 0.5) * 0.22 * w1;
      albedo = mix(albedo, crop, fieldMask * 0.46 * w64);
    }

    // 4. Forest floor + Seamless Distant Aerial Forest Canopy (matches dark-green 3D/impostor forest to the horizon!)
    if (forestW > 0.02) {
      vec3 moss = vec3(0.065, 0.165, 0.055);
      vec3 humus = vec3(0.11, 0.085, 0.050);
      float dapple = smoothstep(0.28, 0.76, n16.x * 0.5 + n4.x * 0.5);
      vec3 floorCol = mix(humus, moss, dapple * 0.75) * clamp(1.0 + microVar * 1.15, 0.58, 1.45);
      // Fallen leaves and needles
      floorCol = floorCol * mix(1.0, stones.w, w4) + stones.rgb;
      albedo = mix(albedo, floorCol, forestW * 0.78);

      // Aerial canopy carpet beyond ~1.4 km: textured dark conifer/broadleaf crown clusters so far impostors
      // dissolve invisibly into forested mountain ranges all the way to the 90 km horizon!
      // (in the jungle of a great river from close by: no ground is seen between its crowns)
      float canopyDistW = smoothstep(mix(1100.0, 350.0, uCity.z), mix(4600.0, 1500.0, uCity.z), dist) * (1.0 - smoothstep(42000.0, 105000.0, dist));
      if (canopyDistW > 0.005) {
        float crownCluster = n16.x * 0.62 + n64.x * 0.38;
        float standPatch = smoothstep(0.24, 0.78, n64.x);
        float crownBump = smoothstep(0.22, 0.82, crownCluster);
        vec3 pineCanopy = vec3(0.032, 0.088, 0.036);
        vec3 leafCanopy = vec3(0.078, 0.158, 0.044);
        vec3 warmCanopy = vec3(0.155, 0.145, 0.048);
        vec3 aerialForest = mix(pineCanopy, leafCanopy, standPatch * 0.68);
        aerialForest = mix(aerialForest, warmCanopy, smoothstep(0.76, 0.94, n16.x) * 0.28);
        aerialForest = mix(aerialForest, mix(vec3(0.050, 0.150, 0.030), vec3(0.105, 0.225, 0.050), n16.x), uCity.z);
        // Inter-crown shadow crevices & sunlit crown tops matching 3D/impostor forest contrast
        aerialForest *= (0.56 + 0.68 * crownBump);
        albedo = mix(albedo, aerialForest, forestW * canopyDistW * 0.88);
        normalGain = mix(normalGain, 1.65, forestW * canopyDistW);
      } else {
        normalGain = mix(normalGain, 1.15, forestW);
      }
    }

    vec3 cityGround = vec3(0.0);
    // 4c. Megacity ground: no lawns between towers, just grimy slab paving
    if (uCity.x > 0.02 && urbanW > 0.02 && beachW < 0.5) {
      vec2 slab = abs(fract(surfXY / 2.4) - 0.5);
      float joint = 1.0 - 0.35 * smoothstep(0.47, 0.495, max(slab.x, slab.y)) * w1;
      // Slabs differ a little; some courts are asphalt, some are lighter, with weeds in the joints
      vec2 slabId = floor(surfXY / 2.4);
      float slabTone = 0.86 + 0.28 * fract(sin(dot(slabId, vec2(12.9898, 78.233))) * 43758.5453);
      float court = smoothstep(0.46, 0.54, n64.x);
      vec3 paving = mix(vec3(0.225, 0.228, 0.232) * mix(1.0, joint, 0.35), vec3(0.295, 0.285, 0.265) * joint * mix(1.0, slabTone, w1), court) * (0.88 + 0.24 * n16.x);
      paving *= 1.0 - 0.13 * smoothstep(0.62, 0.82, n4.x) * w4;
      float weeds = smoothstep(0.455, 0.49, max(slab.x, slab.y)) * smoothstep(0.52, 0.66, n4.x) * w1 * court;
      paving = mix(paving, vec3(0.115, 0.140, 0.075), weeds * 0.55);
/*SLABS*/      float pv = smoothstep(0.03, 0.18, urbanW) * uCity.x;
      cityGround = paving;
      albedo = mix(albedo, paving, pv * 0.94);
      rough = mix(rough, 0.42, pv);
      normalGain = mix(normalGain, 0.10, pv);
    }

    // 5. Beaches & wet shoreline: wind sand ripples + glossy wet sand + quartz sparkle
    if (beachW > 0.02) {
      float wetW = 1.0 - smoothstep(0.45, 1.15, elev + (n4.x - 0.5) * 0.35);
      float ripple = 0.5 + 0.5 * sin((surfXY.x * 0.82 + surfXY.y * 0.57) * 2.8 + n4.x * 3.6);
      vec3 drySand = vec3(0.66, 0.59, 0.44) * (1.0 + (ripple - 0.5) * 0.14 * w4 + (n1.x - 0.5) * 0.18 * w1 + (n025.x - 0.5) * 0.16 * w025);
      vec3 wetSand = vec3(0.33, 0.29, 0.21) * (1.0 + (n1.x - 0.5) * 0.18 * w1 + (n16.x - 0.5) * 0.24 * w16 + (n4.x - 0.5) * 0.20 * w4);
      albedo = mix(albedo, mix(drySand, wetSand, wetW), beachW * mix(0.85, 1.0, wetW));
      rough = mix(rough, mix(0.90, 0.30, 1.0 - smoothstep(0.10, 0.45, elev + (n4.x - 0.5) * 0.2)), beachW);
      microSparkle += beachW * (1.0 - wetW) * pow(max(0.0, n025.x - 0.66) / 0.34, 5.5) * w025 * 0.55;
      normalGain = mix(normalGain, 0.72, beachW);
      // Shingle in bands and tongues, more of it on some shores than on others
      float shingle = beachW * strand;
      if (shingle > 0.02) {
        albedo *= 1.0 - 0.4 * smoothstep(0.0, 0.35, shingle);
        normalGain *= 1.0 - 0.5 * shingle;
      }
      // Whole stones, none half seen through
      albedo = mix(albedo, albedo * stones.w + stones.rgb * mix(1.0, 0.62, wetW), smoothstep(0.02, 0.10, beachW));
    }

    if (bankW > 0.01) {
      // Floods leave sand in the lee and cobbles in bars; damp towards the water
      float bars = smoothstep(0.36, 0.60, n16.x * 0.5 + n4.x * 0.5);
      vec3 grit = mix(vec3(0.33, 0.30, 0.245), vec3(0.235, 0.225, 0.205), bars) * (0.80 + 0.25 * n1.x + 0.15 * n025.x);
      vec3 cobbles = (grit * 0.75) * stones.w + stones.rgb;
      float bank = bankW * (1.0 - snowW);
      albedo = mix(albedo, mix(grit, cobbles, mix(0.65, 1.0, bars)), bank);
      rough = mix(rough, 0.84, bank);
      normalGain = mix(normalGain, 0.55, bank);
      surfAo = mix(surfAo, 1.0, bank);
    }

    // 6. Desert / arid plains: wind-blown ripples & rocky ochre scree
    if (desertW > 0.02) {
      float duneRip = 0.5 + 0.5 * sin((surfXY.x * 0.75 - surfXY.y * 0.66) * 1.4 + n16.x * 4.2);
      float pebble = smoothstep(0.66, 0.86, n1.x) * 0.20 - smoothstep(0.34, 0.14, n1.x) * 0.22;
      albedo *= mix(1.0, clamp(1.0 + (duneRip - 0.5) * 0.18 * w4 + pebble * w1 + microVar * 0.8, 0.60, 1.42), desertW);
      normalGain = mix(normalGain, 1.15, desertW);
    }
    float rust = desertW * smoothstep(0.38, 0.50, warm) * smoothstep(-0.10, -0.18, moist) * (1.0 - clamp(cover.x + cover.y + cover.z + cover.w, 0.0, 1.0));
    if (rust > 0.01) {
      // Red badlands: layers of rust, ochre and pale clay follow the height
      float band = 0.5 + 0.5 * sin(elev * 0.55 + n64.x * 5.0 + n16.x * 1.5);
      vec3 clay = mix(vec3(0.430, 0.170, 0.085), vec3(0.560, 0.330, 0.170), band);
      albedo = mix(albedo, clay * (0.72 + 0.56 * (n4.x * 0.5 + n16.x * 0.5)), rust * 0.88);
    }
    if (cover.x > 0.01) {
      // Sand sea: ripples across the wind, paler crests
      float rip = 0.5 + 0.5 * sin(surfXY.x * 5.2 + surfXY.y * 2.1 + n4.x * 5.0 + n16.x * 6.0);
      vec3 sand = mix(vec3(0.62, 0.38, 0.19), vec3(0.80, 0.57, 0.33), clamp(0.5 + (n64.x - 0.5) * 1.2 + (N0.x + N0.z) * 0.6, 0.0, 1.0));
      sand *= 1.0 + (rip - 0.5) * 0.20 * w1 + (n006.x - 0.5) * 0.16 * w006 + g002 * 0.3;
      albedo = mix(albedo, sand, max(cover.x, 0.9 * drifted));
      normalGain = mix(normalGain, 0.30, max(cover.x, 0.9 * drifted));
      microSparkle += cover.x * pow(max(0.0, n006.x - 0.66) / 0.34, 6.0) * w006 * 0.5;
    }
    if (cover.w > 0.01) {
      // Salt crust in polygons with raised rims, damp in the low spots
      vec2 sp = surfXY / 7.0 + (n16.yz - 0.5) * 0.10;
      vec2 near = groundCells(sp);
      float rim = (1.0 - smoothstep(0.02, 0.10, near.y - near.x)) * w1;
      float damp = smoothstep(0.62, 0.80, n64.x) * w64;
      vec3 salt = mix(vec3(0.86, 0.85, 0.82), vec3(0.62, 0.68, 0.70), damp) * (1.0 - 0.10 * n4.x * w4);
      salt = mix(salt, vec3(0.97, 0.96, 0.93), rim * 0.8) * (1.0 - 0.16 * smoothstep(0.10, 0.24, near.y - near.x) * w1);
      albedo = mix(albedo, salt, cover.w);
      rough = mix(rough, mix(0.70, 0.16, damp), cover.w);
      normalGain = mix(normalGain, 0.12 + 0.5 * rim, cover.w);
    }
    if (cover.y > 0.01) {
      // Peat and moss between the pools
      vec3 peat = mix(vec3(0.095, 0.075, 0.048), vec3(0.150, 0.215, 0.062), smoothstep(0.30, 0.66, n4.x * 0.6 + n16.x * 0.4));
      peat = mix(peat, vec3(0.270, 0.230, 0.090), smoothstep(0.62, 0.80, n16.x) * 0.6);
      albedo = mix(albedo, peat * (0.8 + 0.4 * n1.x), cover.y * 0.8 * (1.0 - urbanW));
      rough = mix(rough, 0.45, cover.y);
    }
    if (tundraPolygons(warm, snowW, slope) > 0.01 && w4 > 0.01) {
      // Frost has drawn the ground into polygons
      vec2 near = groundCells(surfXY / 16.0 + (n16.yz - 0.5) * 0.16);
      float crackT = 1.0 - smoothstep(0.03, 0.13, near.y - near.x);
      albedo = mix(albedo, vec3(0.055, 0.075, 0.050), crackT * 0.55 * w4 * tundraPolygons(warm, snowW, slope) * (1.0 - urbanW) * (1.0 - forestW));
    }

#ifndef FAR_GROUND
    // Dead stalks and roots over crumbs of earth: the ground between the living plants
    float litter = w025 * smoothstep(0.0, 0.25, w006) * (1.0 - snowW) * (1.0 - beachW) * (1.0 - bankW) * (1.0 - urbanW) * (1.0 - clamp(cover.x + cover.z + cover.w, 0.0, 1.0)) * grows * (1.0 - cliffW) * step(mobile, 0.5);
    if (litter > 0.02) {
      vec3 bent = n1.yzw * 0.5;
      float a = pNoise3Grad(vec3(dot(detailP, vec3(31.0, -17.0, 9.0)), dot(detailP, vec3(3.0, 4.0, -2.0)), dot(detailP, vec3(-2.0, 3.0, 5.0))) + bent, 4096.0).x;
      float b = pNoise3Grad(vec3(dot(detailP, vec3(11.0, 23.0, 27.0)), dot(detailP, vec3(4.0, -3.0, 1.0)), dot(detailP, vec3(2.0, 3.0, -4.0))) - bent, 4096.0).x;
      float stalk = smoothstep(0.60, 0.74, max(a, b)), gap = 1.0 - smoothstep(0.30, 0.46, max(a, b));
      vec3 straw = mix(albedo * 1.25, mix(vec3(0.37, 0.30, 0.17), vec3(0.24, 0.17, 0.09), smoothstep(0.0, 0.2, moist)), 0.55);
      albedo = mix(albedo, straw, stalk * 0.62 * litter);
      albedo *= 1.0 - 0.42 * gap * litter;
      albedo *= 1.0 + (n006.x - 0.5) * 0.55 * w006 + g002 * 0.7;
      normalGain *= 1.0 - 0.45 * litter;
    }
#endif
    // Below the snow, where nothing grows: rubble and splinters of the rock over coarse grit
    float barren = (1.0 - grows) * (1.0 - urbanW) * (1.0 - snowW) * detailBiomeW;
    if (barren > 0.01) {
      vec3 grit = mix(vec3(0.205, 0.195, 0.178), vec3(0.300, 0.282, 0.250), clamp(0.5 + (n16.x - 0.5) * 1.1 * w16 + (n4.x - 0.5) * 0.9 * w4, 0.0, 1.0));
      grit *= clamp(1.0 + (n1.x - 0.5) * 0.35 * w1 + (n025.x - 0.5) * 0.45 * w025 + (n006.x - 0.5) * 0.5 * w006, 0.5, 1.5);
      albedo = mix(albedo, grit * mix(1.0, stones.w, w4) + stones.rgb, barren * 0.94);
      rough = mix(rough, 0.92, barren);
      normalGain = mix(normalGain, 0.85, barren);
    } else if (strewn > 0.0 && forestW < 0.5) {
      // A few stones lie everywhere
      albedo = albedo * stones.w + stones.rgb * (1.0 - snowW);
    }

    // 7. Cliffs, canyons & alpine rock: tilted geological strata + iron-oxide veins + mossy ledges + fractured crevices
    if (cliffW > 0.02) {
      float tiltElev = elev * 0.24 + (surfXY.x * 0.018 - surfXY.y * 0.012);
      float strataA = 0.5 + 0.5 * sin(tiltElev + n64.x * 5.2 + n16.x * 2.6 + n4.x * 0.95);
      float strataB = 0.5 + 0.5 * sin(tiltElev * 2.7 + n16.x * 3.8);
      float strata = strataA * 0.68 + strataB * 0.32;
      // The beds lie tilted and folded, elsewhere otherwise
      float lie = elev + (n64.x - 0.5) * 30.0 + (n16.x - 0.5) * 5.0 + (n4.x - 0.5) * 0.9 * w4 + (n1.x - 0.5) * 0.16 * w1;
      vec3 rise = up + n64.yzw * (30.0 / 64.0) + n16.yzw * (5.0 / 16.0);
      crag = w16 * cliffW > 0.03 ? cragged(detailP, n4.yzw + n1.yzw * 0.35, lie, rise / max(length(rise), 0.5), vec3(w4, w1, w025)) : crag;
      // Broken, not smooth
      crag.yzw += (n1.yzw * 0.16 * w1 + n025.yzw * 0.10 * w025) * cliffW;
      crag.x = clamp(crag.x + (n1.x - 0.5) * 0.22 * w1 + (n025.x - 0.5) * 0.16 * w025, 0.0, 1.0);
      // Earth and turf keep in the hollows and on ledges, the less the steeper it is
      float hold = 1.0 - smoothstep(0.24, 0.58, slope + (n16.x - 0.5) * 0.34 * w16 + (n64.x - 0.5) * 0.16 * w64);
      hold *= mix(0.35, 1.0, grows);
      float bare = smoothstep(-0.07, 0.07, crag.x - mix(0.22, 0.82, hold) + (n1.x - 0.5) * 0.30 * w1 + (n025.x - 0.5) * 0.14 * w025);
      cragW = cliffW * w16 * (1.0 - snowW) * mix(0.12, 1.0, bare);
      vec3 redRock = mix(vec3(0.44, 0.20, 0.12), vec3(0.70, 0.44, 0.26), strata);
      vec3 slateDark = vec3(0.232, 0.232, 0.230);
      vec3 graniteLit = vec3(0.345, 0.337, 0.315);
      vec3 ironOchre = vec3(0.44, 0.28, 0.17);
      vec3 alpineRock = mix(slateDark, graniteLit, strata);
      alpineRock = mix(alpineRock, ironOchre, smoothstep(0.68, 0.90, n64.x * 0.6 + strataB * 0.4) * 0.26);
      if (canyonW > 0.02) {
        // Thick beds of different stone, level all along the canyon
        float bed = elev * 0.0125 + (n64.x - 0.5) * 0.22;
        float id = floor(bed), h = fract(sin(id * 91.7) * 4375.5), edge = smoothstep(0.0, 0.10, fract(bed));
        vec3 a = mix(vec3(0.50, 0.21, 0.12), vec3(0.74, 0.55, 0.38), h * h), b = vec3(fract(sin((id - 1.0) * 91.7) * 4375.5));
        b = mix(vec3(0.50, 0.21, 0.12), vec3(0.74, 0.55, 0.38), b * b);
        redRock = mix(redRock, mix(b, a, edge), 0.66) * (0.86 + 0.24 * strata);
      }
      // Hot deserts have sandstone
      float sandstone = (1.0 - smoothstep(-0.22, -0.06, moist)) * smoothstep(0.34, 0.48, warm);
      vec3 rockCol = mix(alpineRock, mix(redRock, vec3(0.56, 0.42, 0.27) * (0.75 + 0.4 * strata), 0.6 * (1.0 - canyonW)), max(canyonW, 0.85 * sandstone));
      // Moss & lichen clinging to flatter horizontal rock ledges below snowline
      float ledgeMoss = smoothstep(0.62, 0.86, dot(N0, up)) * (1.0 - snowW) * smoothstep(-0.18, 0.22, moist) * grows * grows;
      rockCol = mix(rockCol, vec3(0.13, 0.21, 0.085), ledgeMoss * 0.48 * w16);
      rockCol *= mix(0.88, clamp(0.38 + 1.05 * crag.x, 0.34, 1.12), w16) * (1.0 + (n1.x - 0.5) * 0.18 * w1 + (n025.x - 0.5) * 0.30 * w025) * (1.0 + (n006.x - 0.5) * 0.45 * w006 + g002 * 0.5);
      // Dark stains and black lichen in blotches
      rockCol *= 1.0 - 0.24 * smoothstep(0.54, 0.74, n4.x * 0.45 + n1.x * 0.35 + n025.x * 0.20) * w1;
      // Pale crusts of lichen, rust where water runs
      float crust = n1.x * 0.45 + n025.x * 0.55;
      rockCol = mix(rockCol, vec3(0.36, 0.38, 0.27), smoothstep(0.63, 0.70, crust) * 0.42 * w025 * (1.0 - canyonW));
      rockCol = mix(rockCol, vec3(0.46, 0.19, 0.06), smoothstep(0.66, 0.72, n025.x) * smoothstep(0.56, 0.66, n006.x) * 0.26 * w006 * (1.0 - canyonW));
      vec3 earth = mix(vec3(0.135, 0.112, 0.080), vec3(0.205, 0.178, 0.130), n1.x) * mix(1.0, 0.72 + 0.56 * n025.x, w025);
      vec3 turf = mix(vec3(0.225, 0.225, 0.095), vec3(0.090, 0.165, 0.048), clamp(moist * 1.3 + 0.45 + (n16.x - 0.5) * 0.7, 0.0, 1.0)) * (0.70 + 0.60 * mix(n025.x, n006.x, 0.5 * w006));
      earth = mix(earth, vec3(0.47, 0.35, 0.21) * (0.75 + 0.5 * n1.x), 0.85 * sandstone);
      earth = mix(earth, turf, smoothstep(0.28, 0.50, n4.x * 0.55 + n1.x * 0.45) * smoothstep(-0.18, 0.05, moist) * (1.0 - snowW) * grows);
      earth = mix(earth * stones.w + stones.rgb, redRock * 0.72, canyonW);
      // From afar the two are one mean colour
      rockCol = mix(rockCol, earth, (1.0 - bare) * mix(0.55, 1.0, w4));
      albedo = mix(albedo, rockCol, cliffW * 0.90);
      rough = mix(rough, 0.92, cliffW);
      normalGain = mix(normalGain, mix(1.35, mix(0.75, 0.40, bare), w4), cliffW);
      surfAo *= mix(1.0, 0.55 + 0.75 * min(crag.x, 0.60), cliffW * w16);
    }

    // 8. Alpine snow & polar ice: wind-carved sastrugi + sunlit ice crystal micro-sparkle
    if (snowW > 0.02) {
      // Blown into long low ridges across the wind, pressed smooth between them
      vec2 blown = vec2(surfXY.x * 0.62 + surfXY.y * 0.78, surfXY.y * 0.62 - surfXY.x * 0.78);
      vec4 dune = w4 > 0.01 ? pNoise3Grad(vec3(blown.x * 0.55 + n16.x * 1.6, blown.y * 0.13, 3.0), 4096.0) : vec4(0.5, 0.0, 0.0, 0.0);
      vec4 rib = w1 > 0.01 ? pNoise3Grad(vec3(blown.x * 2.6 + dune.x * 2.0, blown.y * 0.55, 9.0), 4096.0) : vec4(0.5, 0.0, 0.0, 0.0);
      vec3 snowCol = mix(vec3(0.80, 0.85, 0.92), vec3(0.93, 0.95, 0.98), 0.35 + 0.65 * dune.x);
      snowCol *= 1.0 + (n64.x - 0.5) * 0.06 * w64 + (n025.x - 0.5) * 0.05 * w025;
      // Damp ground along its edge
      albedo *= 1.0 - 0.30 * smoothstep(0.0, 0.5, snowW) * w4;
      albedo = mix(albedo, snowCol * (1.0 - 0.34 * aloft), snowW * 0.97);
      rough = mix(rough, 0.62, snowW);
      surfAo = mix(surfAo, 1.0, snowW * 0.7);
      snowOut = snowW;
      vec3 across = east * 0.62 + north * 0.78, along = north * 0.62 - east * 0.78;
      snowRelief = ((across * dune.y * 0.55 + along * dune.z * 0.13) * 0.34 * w4 + (across * rib.y * 2.6 + along * rib.z * 0.55) * 0.022 * w1) * snowW;
      // Here and there the wind has swept the snow off old ice: faint, and with no edge to it.
      // Not by the slope, which comes from the corners of the mesh and would show them
      float iceW = snowW * smoothstep(0.50, 0.78, n64.x * 0.55 + n16.x * 0.30 + n4.x * 0.15) * smoothstep(0.45, 0.70, nKmB.x) * w16;
      albedo = mix(albedo, vec3(0.60, 0.76, 0.86), iceW * 0.35);
      rough = mix(rough, 0.34, iceW * 0.7);
      normalGain = mix(normalGain, 0.16, snowW);
      cragW *= 1.0 - snowW;
    }

    if (cover.z > 0.01) {
      float rockW = min(cover.z, 1.0) * (1.0 - snowW * 0.8);
      float rope = 0.5 + 0.5 * sin(n4.x * 14.0 + n16.x * 9.0);
      vec3 basalt = mix(vec3(0.030, 0.029, 0.032), vec3(0.105, 0.088, 0.080), n4.x * 0.6 + n1.x * 0.4) * (0.75 + 0.5 * rope * w4);
      basalt = mix(basalt, vec3(0.26, 0.085, 0.045), smoothstep(0.62, 0.80, n64.x) * 0.6);
      basalt = mix(basalt, vec3(0.52, 0.46, 0.10), smoothstep(0.74, 0.86, n16.x) * 0.35 * w16);
      albedo = mix(albedo, basalt, rockW);
      normalGain = mix(normalGain, 1.7, rockW);
      float hot = clamp(cover.z - 1.0, 0.0, 1.0);
      if (hot > 0.01) {
        // Crust adrift on the melt, glowing in its cracks
        vec2 near = groundCells(surfXY / 9.0 + vec2(timeSec * 0.012, timeSec * 0.007) + (n4.yz - 0.5) * 0.25);
        float seam = 1.0 - smoothstep(0.02, 0.16 + 0.10 * n16.x, near.y - near.x);
        float glow = hot * mix(0.40, seam + 0.10 * n4.x, max(w4, 0.0));
        lava = mix(vec3(1.0, 0.09, 0.008), vec3(1.0, 0.42, 0.06), seam) * glow * (3.2 + 0.7 * sin(timeSec * 0.8 + n16.x * 12.0));
        albedo *= 1.0 - 0.6 * hot;
      }
    }

    // 9. Urban ground & High-Altitude 2D City Master Map Far-View!
    // Up close: clean neighborhood lawns, warm courtyard lots & CBD stone plazas under real 3D buildings/roads.
    // From high altitude (1.5 km .. 450 km): crisp 2D aerial city map (arterial grid, downtown steel core, suburban blocks)!
    if (urbanPlanetary > 0.05) {
      vec2 lotUv = abs(fract(surfXY * (1.0 / 16.0)) - 0.5);
      float pave = 1.0 - smoothstep(0.45, 0.49, max(lotUv.x, lotUv.y)) * 0.14 * w4;
      vec3 concrete = vec3(0.32, 0.32, 0.31) * pave * (1.0 + (n16.x - 0.5) * 0.16 * w16 + (n1.x - 0.5) * 0.14 * w1);
      vec3 yardLawn = mix(vec3(0.15, 0.26, 0.082), vec3(0.25, 0.28, 0.13), smoothstep(-0.25, 0.05, -moist))
                    * (1.0 + (n4.x - 0.5) * 0.16 * w4);
      float corePave = smoothstep(0.45, 0.80, urbanPlanetary);
      vec3 nearUCol = mix(mix(yardLawn, concrete, 0.24), concrete, corePave);
      float lawnW = 0.0, bank = 0.0;
/*LAWN*/      nearUCol = mix(nearUCol, cityGround, uCity.x * step(0.001, cityGround.r) * (1.0 - bank));
      albedo = mix(albedo, nearUCol, mix(urbanW * 0.82, smoothstep(0.02, 0.30, urbanW), lawnW));

      // Aerial 2D City Map Far-View (dissolves seamlessly from 3D skyline -> crisp 2D metropolitan plan!)
      float aerialCityW = smoothstep(1200.0, 5200.0, dist) * (1.0 - smoothstep(260000.0, 950000.0, dist));
      if (aerialCityW > 0.005) {
        float cWarp = pNoise3Grad(up * 420.0, 512.0).x;
        float cGrid = pNoise3Grad(up * 1350.0, 1024.0).x;
        // Organic street-grid blocks & arterial avenues visible from aircraft & LEO!
        vec2 gCoord = surfXY * (1.0 / 135.0) + vec2(cWarp * 1.4, (1.0 - cWarp) * 1.4);
        vec2 gf = abs(fract(gCoord) - 0.5);
        float streetLine = (1.0 - smoothstep(0.42, 0.48, max(gf.x, gf.y))) * w64;
        vec3 cbdAerial = vec3(0.34, 0.35, 0.38);
        vec3 resAerial = mix(vec3(0.38, 0.37, 0.34), vec3(0.26, 0.30, 0.23), 0.35);
        vec3 mapCol = mix(resAerial, cbdAerial, smoothstep(0.32, 0.72, urbanPlanetary));
        mapCol *= (0.82 + 0.34 * cGrid) * mix(0.72, 1.06, streetLine);
        float mapAlpha = clamp(smoothstep(0.06, 0.34, urbanPlanetary) * aerialCityW * 0.90, 0.0, 0.92) * (1.0 - planW);
        albedo = mix(albedo, mapCol, mapAlpha);
      }
      rough = mix(rough, 0.82, urbanPlanetary * 0.85);
      normalGain = mix(normalGain, 0.62, urbanW);
    }
    if (planW > 0.004) {
      albedo = mix(albedo, plan.rgb * plan.rgb * 0.92, planW * farW * 0.94);
      normalGain *= 1.0 - planW * farW * 0.8;
    }

    // Global multi-scale albedo crispness for remaining blended terrain
    albedo *= clamp(1.0 + macroVar * 0.55 + microVar * 0.50, 0.62, 1.42);

    // 10. Organic riverbanks (noise-perturbed shoreline!) + physical Fresnel/glitter water matching sea_fs!
    if (rEdge > 0.16) {
      // Stones and bars that stand dry in the river are gravel too
      float bankW = smoothstep(0.16, 0.36, rEdge) * (1.0 - smoothstep(0.36, 0.58, rEdge) * (1.0 - patchW));
      vec3 wetBank = mix(vec3(0.24, 0.21, 0.15), vec3(0.12, 0.11, 0.08), smoothstep(2.0, 16.0, elev));
      vec3 bankC = wetBank * (1.0 + (n1.x - 0.5) * 0.28 * w1);
      float bars = gritty * w4 * smoothstep(0.16, 0.22, rEdge);
      // Sand and grit between the stones that the river has left
      bankC = mix(bankC, vec3(0.215, 0.185, 0.140) * (0.75 + 0.30 * n1.x + 0.20 * n025.x), 0.75 * bars);
      albedo = mix(albedo, bankC, max(bankW * 0.82, 0.9 * bars * (1.0 - smoothstep(0.36, 0.58, rEdge) * (1.0 - patchW))));
      rough = mix(rough, mix(0.45, 0.88, 1.0 - smoothstep(0.26, 0.38, rEdge)), bankW);
      if (bars > 0.0) {
        // The stones are whole up to the edge: fewer of them there, but none half seen through. Darker where it is wet
        float whole = w4 * smoothstep(0.0, 0.03, bankW);
        albedo = mix(albedo, (albedo * stones.w + stones.rgb) * mix(1.0, 0.70, smoothstep(0.28, 0.40, rEdge)), whole);
        normalGain *= 1.0 - 0.6 * bankW * bars;
      }
    }
  }

#ifndef FAR_GROUND
  vec3 sandLean = vec3(0.0);
  float sandGlint = 0.0;
  sandy *= (1.0 - snowOut) * (1.0 - smoothstep(0.03, 0.12, pxM));
  // Not on the stones that lie in it
  sandy *= smoothstep(0.55, 0.95, stones.w);
  if (sandy > 0.01) {
    float wet = drifted > 0.5 ? 0.0 : 1.0 - smoothstep(0.45, 1.15, elev + (n4.x - 0.5) * 0.35);
    // The wind has drawn fine ripples in what is dry, a hand apart, steeper on their lee side, and not everywhere
    float drawn = smoothstep(0.030, 0.012, pxM) * (1.0 - wet) * smoothstep(0.40, 0.62, n16.x * 0.55 + n4.x * 0.45);
    if (drawn > 0.01) {
      float turn = dot(detailP, vec3(5.0, 4.0, 5.0)) * 6.2831853 + n4.x * 34.0 + n1.x * 15.0 + n025.x * 2.6;
      sandLean += vec3(0.615, 0.492, 0.615) * (cos(turn) + 0.45 * cos(turn * 2.0 + 0.9)) * (0.10 + 0.12 * n1.x) * drawn;
      albedo *= 1.0 + 0.07 * sin(turn + 0.6) * drawn * sandy;
    }
    vec3 tone = sandGrain(vFine, pxM, wet, sandLean, sandGlint);
    albedo *= mix(vec3(1.0), clamp(1.0 + tone * mix(1.0, 0.75, wet), 0.25, 1.8), sandy);
    sandLean *= sandy;
    sandGlint *= sandy;
    // The soft bumps of the common ground would look like cloth under it
    normalGain *= 1.0 - 0.72 * sandy * w025;
  }
  // Footprints and ruts, seen into along the line of sight
  vec3 treadSlope = vec3(0.0);
  softW = max(softW, snowOut);
  if (uTread[4].x > 0.5 && softW > 0.03 && dist < 90.0) {
    vec2 off = abs(vec2(dot(uTread[0].xyz, vWorld) + uTread[0].w, dot(uTread[1].xyz, vWorld) + uTread[1].w) - 0.5);
    int map = max(off.x, off.y) < 0.46 ? 0 : 1;
    vec2 wide = abs(vec2(dot(uTread[2].xyz, vWorld) + uTread[2].w, dot(uTread[3].xyz, vWorld) + uTread[3].w) - 0.5);
    if (max(wide.x, wide.y) < 0.48 && abs(pressed(vWorld, 1, 0.33)) > 0.002) {
      float D = 0.13 * softW, px = pxM * 0.6;
      vec3 at = vWorld, lat = (up * dot(V, up) - V) / max(dot(V, up), 0.22);
      float hit = pressed(at, map, px);
      if (map == 0 && dist < 26.0) {
        for (int k = 1; k <= 8; k++) {
          float z = D * float(k) / 8.0;
          vec3 q = vWorld + lat * z;
          float h = pressed(q, map, px);
          if (h * D < z) break;
          at = q; hit = h;
        }
      }
      float e = max(map == 0 ? 0.018 : 0.12, px);
      vec3 X = normalize(uTread[map * 2].xyz), Z = normalize(uTread[map * 2 + 1].xyz);
      treadSlope = (X * (pressed(at - X * e, map, px) - pressed(at + X * e, map, px)) + Z * (pressed(at - Z * e, map, px) - pressed(at + Z * e, map, px))) * (D / (2.0 * e));
      float rise = dot(sunDir, up);
      if (rise > 0.0 && map == 0) {
        vec3 way = sunDir - up * rise;
        float run = max(length(way), 1e-3);
        for (int k = 1; k <= 5; k++) {
          float l = 0.035 * float(k);
          float over = (hit - pressed(at + way / run * l, map, px)) * D - l * rise / run;
          treadSun = min(treadSun, 1.0 - smoothstep(0.0, 0.018, over));
        }
      }
      float down = clamp(hit, 0.0, 1.0);
      surfAo *= 1.0 - 0.42 * down * softW;
      albedo *= mix(vec3(1.0), snowOut > 0.5 ? vec3(0.86, 0.91, 0.97) : vec3(0.80), down * softW);
    }
  }
#endif

  // Apply 6-octave tangent-plane micro-normal relief (crisp rock crags, grass blades, sand & gravel!)
  float riverMask = elev > -4.0 ? wetBed : wetBed * step(0.001, patchW);
  if (riverMask > 0.0 && camAltKm < 60.0) {
    // Water lies level: none on the face of a cliff that rises out of it
    vec3 faceN = cross(dFdx(vWorld), dFdy(vWorld));
    riverMask *= smoothstep(0.80, 0.93, abs(dot(faceN, up)) / max(length(faceN), 1e-9));
  }
  normalGain *= (1.0 - riverMask);
  if (w64 > 0.002 && normalGain > 0.01) {
    float seabed = smoothstep(-0.4, -1.6, elev);
    vec3 g = n64.yzw  * (0.26 * w64)
           + n16.yzw  * (0.34 * w16)
           + n4.yzw   * (0.38 * w4)
           + n1.yzw   * (0.36 * w1)
           + n025.yzw * (0.34 * w025) * (1.0 - 0.75 * seabed)
           + n006.yzw * (0.44 * w006) * (1.0 - 0.80 * seabed);
    // Ripples that the swell leaves in the sand, three to a metre
    if (seabed > 0.0 && w025 > 0.0) {
      float turn = dot(detailP, vec3(2.0, 1.0, 2.0)) * 6.2831853 + n4.x * 9.0 + n1.x * 3.5;
      g += vec3(0.667, 0.333, 0.667) * (cos(turn) + 0.35 * cos(turn * 2.0 + 1.0)) * 0.20 * w025 * seabed * smoothstep(0.30, 0.62, n16.x);
    }
    g *= normalGain;
    g += crag.yzw * cragW * (1.0 - riverMask);
    g += snowRelief;
    g -= N0 * dot(g, N0);
    float gLen = length(g);
    if (gLen > 0.88) g *= (0.88 / gLen);
    N = normalize(N - g);
  }
#ifndef FAR_GROUND
  sandLean *= 1.0 - riverMask;
  N = normalize(N - treadSlope - (sandLean - N0 * dot(sandLean, N0)));
#endif
  // The sky reaches less far into valleys
  surfAo *= clamp(1.0 + hollow * 0.0009, 0.45, 1.12);
  surfAo *= mix(1.0, clamp(0.72 + 0.0016 * hollow, 0.30, 1.0) * smoothstep(0.35, 0.95, dot(N0, up)), aloft);

  float sunH = dot(up, sunDir);
  float planetLit = (atmoRaySphere(roKm, sunDir, ATMO_RE - 0.08).x > 0.0) ? 0.0 : 1.0;
  vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
  vec3 sunIrrad = sunTrans * sunInt * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * sunInt;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);

  float ndl = max(dot(N, sunDir), 0.0);
  float cloudVis = isOrbitalOcean ? 1.0 : evalCloudShadow(roKm, up, sunDir, timeSec, uFlags.y, camAltKm);
  float sunVis = ((ndl > 0.001 && !isOrbitalOcean) ? sampleSunShadow(vWorld, normalize(vNormal), sunDir) : 1.0) * cloudVis * treadSun;
  // Softened upright-blade diffuse wrap & backlit PROSPECT leaf transmission on meadows & forest canopy!
  float effVeg = vegW * (1.0 - riverMask);
  float diffLit = mix(ndl, clamp((dot(N, sunDir) + 0.14) / 1.14, 0.0, 1.0), effVeg);
  // Light goes some way through snow
  diffLit = mix(diffLit, clamp((dot(N, sunDir) + 0.10) / 1.10, 0.0, 1.0), snowOut * w4);
  float vegTrans = effVeg * (0.24 - 0.24 * dot(sunDir, V)) * (0.45 + 0.35 * pow(max(dot(-sunDir, V), 0.0), 4.0))
                 * smoothstep(-0.06, 0.18, sunH);

  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), mix(96.0, 14.0, rough)) * mix(0.48, 0.04, rough) * ndl * sunVis;
#ifndef FAR_GROUND
  // The sheen of wet ground does not lie over the stones on it
  spec *= mix(0.2, 1.0, stones.w);
#endif
  // Wind-gust glossy sheen rolling across sun-kissed meadows
  spec += meadowGust * pow(max(dot(N, H), 0.0), 18.0) * 0.13 * ndl * sunVis;
#ifndef FAR_GROUND
  // A few grains have a face that is turned right
  if (sandGlint > 0.01) spec += sandGlint * pow(max(dot(N, H), 0.0), 24.0) * 0.9 * ndl * sunVis;
  if (snowOut > 0.1 && dist < 34.0) {
    // Crystals: each has its own face, and flashes when that is turned right
    vec3 q = floor(detailP * 42.0), in_q = detailP * 42.0 - q - 0.5;
    // A round grain a few millimetres across; from farther off, never less than its pixel
    float grain = clamp(pxM * 42.0 * 0.8, 0.16, 0.6);
    vec3 face = normalize(N + (vec3(pHash3(q), pHash3(q + 19.0), pHash3(q + 47.0)) - 0.5) * 1.5);
    spec += (1.0 - smoothstep(grain * 0.5, grain, length(in_q))) * pow(max(dot(face, H), 0.0), 420.0) * 4.0 * snowOut * sunVis * smoothstep(0.0, 0.1, ndl) * (1.0 - smoothstep(9.0, 34.0, dist));
  }
#endif
  if (microSparkle > 0.001) {
    float spLobe = pow(max(dot(reflect(-sunDir, N), V), 0.0), 12.0);
    spec += microSparkle * spLobe * ndl * sunVis * 0.85;
  }

  vec3 ambSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.07 + 0.93 * dayAmt) + nightLight(N0, dayAmt);
/*BOUNCED*/  ambSky *= multiBounceAO(surfAo, albedo);
  vec3 directLit = sunIrrad * sunVis * (albedo * diffLit + albedo * kLeafTransmission * (vegTrans * 0.55));
  vec3 col = directLit + albedo * ambSky + sunIrrad * spec + lava;
  if (elev > 0.0 && camAltKm < 3.5) {
    col += evalCityLights(vWorld, N, V, rough, albedo);
  }

  // Seamless physical river water optics matching `sea_fs` (Fresnel uSkyViewLut reflection + GGX glitter + estuary teal blend!)
  // Sand is dark where the waves have just been
  col *= 1.0 - 0.45 * seaSide * smoothstep(0.004, 0.03, nearWater.w);
  if (riverMask > 0.005) {
    float rVis = (dot(up, sunDir) > 0.001) ? sampleSunShadow(vWorld, up, sunDir) : 1.0;
    rVis *= cloudVis;
    vec3 bed = col * 0.62;
#ifndef FAR_GROUND
    if (bedW > 0.01) {
      // Sand and grit, and the stones on it
      vec3 floorC = mix(vec3(0.205, 0.170, 0.115), vec3(0.330, 0.285, 0.200), fine) * (0.75 + 0.5 * drift);
      floorC = floorC * stones.w + stones.rgb;
      float net = shallowNet(stoneP, timeSec, max(deep, 0.0));
      vec3 lit = sunIrrad * max(dot(up, sunDir), 0.0) * sunVis * (1.0 + net) + ambSky;
      bed = mix(bed, floorC * lit, bedW);
    }
#endif
    vec3 riverCol = riverWater(detailP, up, V, elev, w16, w4, rVis, sunIrrad, skyMs, dayAmt, current, deep, bed, nearWater, patchW);
    col = mix(col, riverCol, riverMask);
  }

  if (elev < 0.0 && uFlags.z <= 0.01 && camAltKm < 0.6) {
    // Seen from above through the clear water that `sea_fs` lays over it
#ifdef FAR_GROUND
    const float net = 0.0;
#else
    float net = (pxM < 0.42) ? shallowNet(detailP, timeSec, -elev) * (1.0 - smoothstep(0.12, 0.42, pxM)) * smoothstep(0.0, 0.25, -elev) : 0.0;
#endif
    col = (col + albedo * sunIrrad * sunVis * max(dot(up, sunDir), 0.0) * net * dayAmt) * seaThrough(-elev);
  }
  if (elev < -0.5 && uFlags.z > 0.01 && camAltKm < 0.5) {
    vec3 dim = seaDim(vWorld);
    col = (col - lava) * dim + lava + albedo * sunIrrad * dim * caustics(detailP, timeSec) * exp(elev / 16.0) * dayAmt * 1.3 + albedo * diverLamp(vWorld, N);
  }

  // Unified Nighttime City Lights & Space-Visible NASA Black-Marble Illumination (0 m -> 384,000 km Moon view!)
  // At street level (< 750 m), real 3D streetlamps (`evalCityLights`), glowing building windows & lit roads
  // illuminate a naturally dark night ground; beyond ~750 m and from space, crisp golden metropolitan webs bloom!
  if (elev > 0.0 && urbanPlanetary > 0.06) {
    float nightMask = smoothstep(0.08, -0.10, sunH);
    float farCityLightW = max(smoothstep(700.0, 2400.0, dist), smoothstep(0.85, 3.0, camAltKm));
    if (nightMask > 0.005 && farCityLightW > 0.002) {
      float cMacro = pNoise3Grad(up * 260.0, 256.0).x;
      float cMid   = pNoise3Grad(up * 740.0, 512.0).x;
      float cFine  = pNoise3Grad(up * 2100.0, 1024.0).x;
      float cSpark = pNoise3Grad(up * 4800.0, 2048.0).x;
      // Delicate NASA Black-Marble metropolitan cores + razor-thin branching highway filaments & starry nodes!
      float uConc  = pow(clamp(urbanPlanetary, 0.0, 1.0), 1.65);
      float webA   = pow(1.0 - smoothstep(0.0, 0.11, abs(cMid - 0.50)), 2.2);
      float webB   = pow(1.0 - smoothstep(0.0, 0.13, abs(cFine - 0.50)), 2.0);
      float hubs   = smoothstep(0.56, 0.90, cMacro * 0.45 + cMid * 0.55) * smoothstep(0.30, 0.78, urbanPlanetary);
      float nodes  = smoothstep(0.54, 0.92, cFine) * (0.35 + 0.65 * smoothstep(0.35, 0.85, cSpark));
      float filament = (webA * 0.72 + webB * 0.52) * smoothstep(0.10, 0.55, urbanPlanetary);
      float pattern = clamp(hubs * (0.85 + 0.95 * nodes) + filament * (0.42 + 0.65 * uConc) + uConc * nodes * 0.95, 0.0, 1.55);
      vec3 lightCol = mix(vec3(1.00, 0.50, 0.11), vec3(1.00, 0.84, 0.50), clamp(hubs * 0.90 + nodes * 0.45, 0.0, 1.0));
      // Neon districts read as magenta / cyan / amber quarters from the air, merging to gold from orbit
      vec3 district = (cMid < 0.46) ? vec3(0.10, 0.46, 0.90) : ((cMid < 0.60) ? vec3(0.85, 0.10, 0.48) : vec3(1.00, 0.56, 0.18));
      lightCol = mix(district, lightCol, smoothstep(12.0, 90.0, camAltKm));
      float altGain = mix(0.16, 1.1, smoothstep(2.0, 65.0, camAltKm));
      float orbit = smoothstep(60.0, 260.0, camAltKm);
      vec3 lights = lightCol * pattern * altGain * (1.0 - orbit);
      if (orbit > 0.0) {
        float px = length(fwidth(up)) * 6371.0 * 0.7;
        float u = clamp(urbanPlanetary, 0.0, 1.0);
        float metro = townDots(up, 330.0, 17.0, px, u * 0.75);
        float towns = townDots(up, 95.0, 5.0, px, u * 0.80);
        lights += orbit * (vec3(1.00, 0.76, 0.42) * metro * 1.5 + vec3(1.00, 0.62, 0.27) * towns * 1.0 + vec3(1.00, 0.55, 0.22) * u * u * 0.006);
      }
      col += lights * nightMask * farCityLightW * (1.0 - planW);

    }
  }

  // Nearby towns: their own streets and windows
  if (planW > 0.004) {
    float nightP = smoothstep(0.08, -0.10, sunH) * planW * farW;
    if (nightP > 0.004) {
      float glow = plan.a * plan.a;
      float street = smoothstep(0.42, 0.24, max(plan.r, max(plan.g, plan.b)));
      vec3 lamp = mix(mix(vec3(0.42, 0.58, 0.95), vec3(1.00, 0.36, 0.62), smoothstep(-0.03, 0.12, plan.r - plan.b)), vec3(1.00, 0.62, 0.26), street);
      col += lamp * glow * nightP * mix(0.20, 0.75, smoothstep(1.5, 25.0, camAltKm));
    }
  }

  // Ground inside a megacity is lit by the signs above it: damp concrete catching cyan and magenta spill
  if (uCity.x > 0.02 && elev > 0.0) {
    float nC = smoothstep(0.10, -0.08, sunH) * uCity.x * smoothstep(0.10, 0.45, urbanPlanetary) * (1.0 - smoothstep(1500.0, 4500.0, dist));
    if (nC > 0.003) {
      float pool = pNoise3Grad((vWorld + uOriginModMobile.xyz) * (1.0 / 32.0), 128.0).x;
      vec3 spill = mix(vec3(0.030, 0.085, 0.150), vec3(0.130, 0.028, 0.105), smoothstep(0.38, 0.62, pool));
      col += spill * nC * (0.10 + 0.34 * pool);
    }
  }

  float cloudKm = distance(uCamPosAlt.xyz, vWorld) * 0.001, spaceCloudW = uFlags.y * cloudsAfar(cloudKm, camAltKm);
  if (spaceCloudW > 0.01) {
    vec2 cov = orbitalClouds(up, timeSec, uAirInfo.w, cloudKm);
    float cloudLit = smoothstep(-0.08, 0.18, sunH) * max(dot(up, sunDir), 0.0);
    vec3 cloudCol = vec3(0.95, 0.97, 1.0) * (sunIrrad * cloudLit * 1.1 + skyMs * 0.35 * dayAmt);
    // At night only the Moon shows them, faintly
    cloudCol += NIGHT_AMB * 0.9 * (1.0 - dayAmt);
    col = mix(col, cloudCol * cov.y, cov.x * spaceCloudW * 0.82);
  }

  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
    .replace("/*SLABS*/", town_shaders::either(town_shaders::SLABS_GLSL, ""))
    .replace("/*BOUNCED*/", town_shaders::either("  // Warm light off the walls and streets around\n  if (dist < 3000.0) ambSky = mix(ambSky, vec3(dot(ambSky, vec3(0.30, 0.59, 0.11))) * vec3(1.0, 0.99, 0.95), 0.35 * urbanW) + sunIrrad * max(sunH, 0.0) * vec3(0.095, 0.082, 0.066) * urbanW;\n", ""))
    .replace("/*LAWN*/", town_shaders::either(town_shaders::LAWN_GLSL, ""))
}

/// The square of running water of `gpu_river.rs`, and ripples to lay over any water.
const PATCH_GLSL: &str = r#"
uniform sampler2D uRipple;
uniform highp sampler2D uPatchWater; // slope along both axes, foam, depth
uniform highp sampler2D uPatchState; // height above rest, current along both axes, sea
uniform vec4 uPatch[3];              // axes, and where the origin lies on the tile; middle, share, edge (m)

// How far the square holds at `p`, and the place on it
float patchShare(vec3 p, out vec2 uv) {
  vec2 q = vec2(dot(p, uPatch[0].xyz), dot(p, uPatch[1].xyz));
  float edge = max(uPatch[2].w, 1.0);
  uv = q / edge + vec2(uPatch[0].w, uPatch[1].w);
  vec2 m = abs(q - uPatch[2].xy);
  return uPatch[2].z * (1.0 - smoothstep(0.35, 0.45, max(m.x, m.y) / edge));
}

// Same for the sea, where only the shallows are worked out
float shoreShare(vec3 p, float depth, out vec2 uv) {
  return depth < 5.0 ? patchShare(p, uv) * (1.0 - smoothstep(2.8, 5.0, depth)) : 0.0;
}
"#;

/// River water, shared by the terrain (rivers above sea level) and the sea (river mouths) so both draw the
/// very same surface where they meet. `elev` is metres above the sea; `w16`/`w4` fade ripples with distance.
const RIVER_WATER_GLSL: &str = r#"
vec3 riverWater(vec3 detailP, vec3 up, vec3 V, float elev, float w16, float w4, float rVis, vec3 sunIrrad, vec3 skyMs, float dayAmt, vec4 flow, float deep, vec3 bed, vec4 near, float share) {
  vec3 sunDir = uSunDirInt.xyz;
  vec3 camUp = uPlanetUpTime.xyz;
  float camAltKm = uCamPosAlt.w;
  float timeSec = uPlanetUpTime.w;
  vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, up));
  vec3 north = cross(up, east);
  // Ripples ride on the water: two copies that start over in turn, each unseen when it does
  float speed = length(flow.xyz);
  vec2 rp = vec2(dot(detailP, east), dot(detailP, north)), way = vec2(dot(flow.xyz, east), dot(flow.xyz, north));
  float rough = smoothstep(0.5, 3.2, speed);
  vec2 part = fract(vec2(timeSec / 3.0, timeSec / 3.0 + 0.5));
  float turn = abs(part.x * 2.0 - 1.0), churn = 0.0, blot = 0.0;
  vec2 rs = vec2(0.0);
  for (int i = 0; i < 2; i++) {
    float w = (i == 0) ? 1.0 - turn : turn;
    vec2 q = rp - way * ((part[i] - 0.5) * 3.0) + float(i) * 11.3;
    vec4 a = texture(uRipple, q / 41.0 + timeSec * vec2(0.004, 0.002));
    vec4 b = texture(uRipple, q.yx / 11.7 - timeSec * vec2(0.013, -0.008));
    vec4 c = texture(uRipple, q / 3.1 + timeSec * vec2(-0.030, 0.045));
    rs += w * ((a.xy - 0.5) * (0.10 + 0.22 * rough) + (b.yx - 0.5) * (0.14 + 0.34 * rough) + (c.xy - 0.5) * (0.10 + 0.26 * rough));
    churn += w * ((a.z - 0.5) * 0.45 + (b.z - 0.5) * 0.65 + (c.z - 0.5) * 0.65);
    blot += w * (b.w * 0.45 + c.w * 0.55);
  }
  vec3 wrG = east * rs.x + north * rs.y;
  // The water that has been worked out: bow waves, wakes and standing waves
  wrG += (uPatch[0].xyz * near.x + uPatch[1].xyz * near.y) * (1.9 * share);
  wrG -= up * dot(wrG, up);
  vec3 rN = normalize(up - wrG * 0.55);
  float rNdl = max(dot(up, sunDir), 0.0);
  // Match sea_fs shallow-estuary teal near sea level -> rich deep freshwater upstream
  float estuaryBlend = 1.0 - smoothstep(6.0, 130.0, elev);
  vec3 riverBody = mix(vec3(0.011, 0.072, 0.115), vec3(0.016, 0.118, 0.162), estuaryBlend);
  riverBody = mix(riverBody, vec3(0.035, 0.150, 0.150), 0.45 * rough);
  // The rivers of great basins carry silt; still water has let it sink and is dark as tea
  float silt = uCity.z * smoothstep(1.0, 40.0, elev);
  riverBody = mix(riverBody, mix(vec3(0.050, 0.052, 0.026), vec3(0.235, 0.165, 0.085) * (0.94 + 0.12 * blot), smoothstep(-0.8, -0.1, flow.w)), silt);
  vec3 rWater = riverBody * (sunIrrad * rNdl * rVis + max(skyMs * 0.50, vec3(0.002, 0.004, 0.009)) * (0.06 + 0.94 * dayAmt) + nightLight(uPlanetUpTime.xyz, dayAmt));
  float murk = 1.0 + 2.6 * silt;
  rWater = mix(rWater, bed * exp(-deep * vec3(0.62, 0.20, 0.22) * murk), exp(-deep * 0.62 * murk));

  float rNdv = max(dot(rN, V), 0.001);
  float rFresnel = 0.02 + 0.98 * pow(1.0 - rNdv, 5.0);
  vec3 rRefl = reflect(-V, rN);
  if (dot(rRefl, up) < 0.02) rRefl = normalize(rRefl + up * (0.02 - dot(rRefl, up)));
  vec3 rEnv = (camAltKm < 90.0) ? textureLod(uSkyViewLut, skyDirToUv(rRefl, camUp, sunDir), 0.0).rgb : skyMs * 0.42;

  float rRough = 0.25;
  vec3 rH = normalize(sunDir + V);
  float rNdh = max(dot(rN, rH), 0.0);
  float ra2 = rRough * rRough * rRough * rRough;
  float rDen = rNdh * rNdh * (ra2 - 1.0) + 1.0;
  float rD = ra2 / max(ATMO_PI * rDen * rDen, 1e-5);
  vec3 rGlint = sunIrrad * rD * rFresnel * rNdl * rVis * 0.24;

  vec3 rCol = mix(rWater, rEnv, rFresnel * 0.86) + rGlint;
  // Rapids: white where the water tumbles, torn along the current
  float foam = mix(max(flow.w, 0.0) * 0.72, near.z, share);
  // Bubbles hold together in lace, which closes where they are many
  float lace = blot * 0.62 + clamp(0.5 + churn * 1.1, 0.0, 1.0) * 0.38;
  float white = smoothstep(0.98 - 0.62 * foam, 1.20 - 0.56 * foam, lace + 0.18) * smoothstep(0.02, 0.20, foam);
  white = mix(foam * 0.55, white, w16);
  float fNdl = max(dot(normalize(up - wrG * 1.1), sunDir), 0.0);
  vec3 froth = mix(vec3(0.50, 0.66, 0.69), vec3(0.92, 0.95, 0.96), smoothstep(0.30, 0.80, lace)) * (sunIrrad * mix(rNdl, fNdl, 0.8) * rVis + skyMs * 0.45 + nightLight(uPlanetUpTime.xyz, dayAmt));
  return mix(rCol, froth, white * 0.92);
}
"#;

/// Shared swell model. `uWave[i] = (k.xyz, phase)`; amplitudes in metres for a moderate sea.
const SEA_WAVE_GLSL: &str = r#"
uniform vec4 uWave[8];
// As in `waves.rs`
const float WAVE_AMP[8] = float[8](0.44, 0.31, 0.24, 0.16, 0.095, 0.058, 0.034, 0.018);
const float WAVE_LEN[8] = float[8](96.0, 61.0, 41.0, 27.0, 17.0, 11.0, 7.0, 4.3);

// Waves feel the bottom at depth ~ lambda/2, steepen slightly, then are capped by depth-limited breaking
float shoal(float lambda, float depth) {
  float d = max(depth, 0.0);
  return min(1.0 + 0.35 * exp(-d / (0.10 * lambda)), d * 0.30);
}

// Swash: the sheet of water that runs up the beach and drains back, out of step along the shore
float swashUp(vec3 p, float t) {
  float along = pNoise3Grad(p * (1.0 / 64.0), 64.0).x * 9.0 + pNoise3Grad(p * (1.0 / 16.0), 256.0).x * 1.6;
  float s = 0.5 + 0.5 * sin(t * 0.72 + along);
  return 0.08 + 0.50 * s * s;
}
"#;

/// The tiles of `gpu_sea.rs`. Numbers as in `waves.rs`.
pub const SEA_TILES_GLSL: &str = r#"
#ifdef SEA_TILES
precision highp sampler2DArray;
uniform sampler2DArray uSeaWay;
uniform sampler2DArray uSeaSlope;
uniform vec4 uSeaPlane[4]; // downwind, share; to its right, wind (m/s) and storm (0..1)
uniform vec2 uSeaAt[6];
const vec3 SEA_TILE_M = vec3(503.0, 83.0, 13.0);

// Height of the highest third of the waves
float seaHigh() {
  float w = uSeaPlane[1].w;
  return 0.0016 * sqrt(min(22500.0 * w * w / 9.81, 150000.0) / 9.81) * w * (1.0 + 1.6 * smoothstep(14.0, 25.0, w));
}

vec3 seaGrown(float depth, float river) {
  float d = max(depth, 0.0);
  vec3 open = vec3(0.45 + 0.55 * smoothstep(5.0, 80.0, d), vec2(0.7 + 0.3 * smoothstep(3.0, 40.0, d)));
  open.x = min(open.x, (1.0 + 0.24 * d) / max(seaHigh(), 0.1));
  return min(open * (1.0 + 0.35 * exp(-d / vec3(6.0, 0.7, 0.1))), vec3(d * 0.15)) * (1.0 - 0.85 * river);
}

vec3 seaSpot(int plane, int tile, vec3 p) {
  vec2 q = vec2(dot(p, uSeaPlane[plane * 2].xyz), dot(p, uSeaPlane[plane * 2 + 1].xyz));
  return vec3(q / SEA_TILE_M[tile] + uSeaAt[plane * 3 + tile], float(tile));
}
#endif
"#;

fn sea_head(tiles: bool) -> &'static str {
    if tiles { "#version 300 es\n#define SEA_TILES\n" } else { "#version 300 es\n" }
}

pub fn sea_vs(tiles: bool) -> String {
    format!(
        "{}precision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec2 aDepth;\n\
         {FRAME_UBO_GLSL}\n{PERIODIC_NOISE_GLSL}\n{SEA_WAVE_GLSL}\n{SEA_TILES_GLSL}\n{PATCH_GLSL}\n\
         uniform vec3 uTileRelCenter;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout float vDepth;\nout float vRiver;\nout float vPxPerM;\nout vec3 vBase;\nout float vLift;\n{}",
        sea_head(tiles),
        r#"
void main() {
  vec3 base = aPos + uTileRelCenter;
  vec3 wPos = base;
  float dist = distance(uCamPosAlt.xyz, base);
  vec3 dp = base + uOriginModMobile.xyz;
  float lift = 0.0;
#ifdef SEA_TILES
  if (dist < 9000.0) {
    vec3 grown = seaGrown(aDepth.x, aDepth.y);
    vec3 way = vec3(0.0);
    // No waves shorter than the mesh can carry
    float step = max(4.2, dist * 0.045);
    for (int c = 0; c < 2; c++) {
      float lod = log2(step * 0.7 * 256.0 / SEA_TILE_M[c]) + SEA_FEWER;
      if (lod > 7.0) continue;
      for (int p = 0; p < 2; p++) {
        float share = uSeaPlane[p * 2].w;
        if (share <= 0.0) continue;
        vec3 w = textureLod(uSeaWay, seaSpot(p, c, base), max(lod, 0.0)).xyz * (share * grown[c]);
        way += uSeaPlane[p * 2].xyz * w.x + uSeaPlane[p * 2 + 1].xyz * w.z;
        lift += w.y;
      }
    }
    way -= aNormal * dot(way, aNormal);
    float nearShore = (1.0 - smoothstep(0.4, 2.6, aDepth.x)) * (1.0 - aDepth.y);
    if (nearShore > 0.0) lift += swashUp(dp, uPlanetUpTime.w) * nearShore * (1.0 - smoothstep(260.0, 500.0, dist));
    vec2 uv;
    float worked = shoreShare(base, aDepth.x, uv);
    if (worked > 0.0) {
      lift = mix(lift, textureLod(uPatchState, uv, 0.0).x, worked);
      way *= 1.0 - worked;
    }
    // The eye is either above the water or under it, never inside a crest
    float eye = uCamPosAlt.w * 1000.0, wild = max(seaHigh() - 3.0, 0.0), close = 1.0 - smoothstep(6.0, 28.0 + 2.5 * wild, dist);
    if (close > 0.0 && abs(eye) < 8.0 + wild) lift = mix(lift, (eye > 0.0) ? min(lift, eye - 0.7) : max(lift, eye + 0.6), close);
    wPos += aNormal * lift + way;
  }
#else
  if (dist < 520.0) {
    vec3 side = vec3(0.0);
    for (int i = 0; i < 5; i++) {
      float L = WAVE_LEN[i];
      // Fade each component out before the mesh gets too coarse to carry it
      float w = 1.0 - smoothstep(2.4 * L, 4.6 * L, dist);
      if (w <= 0.0) continue;
      float a = WAVE_AMP[i] * w * shoal(L, aDepth.x) * (1.0 - 0.85 * aDepth.y);
      float ph = dot(uWave[i].xyz, dp) - uWave[i].w;
      lift += a * cos(ph);
      side -= normalize(uWave[i].xyz) * (a * 0.8 * sin(ph));
    }
    float nearShore = (1.0 - smoothstep(0.4, 2.6, aDepth.x)) * (1.0 - aDepth.y);
    if (nearShore > 0.0) lift += swashUp(dp, uPlanetUpTime.w) * nearShore * (1.0 - smoothstep(260.0, 500.0, dist));
    wPos += aNormal * lift + side;
  }
#endif
  vWorld = wPos;
  vBase = base;
  vLift = lift;
  vNormal = aNormal;
  vDepth = aDepth.x;
  vRiver = aDepth.y;
  vPxPerM = dist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

pub fn sea_fs(tiles: bool) -> String {
    format!(
        "{}precision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform sampler2D uSkyViewLut;\n\
         uniform vec4 uWake;\nuniform vec4 uWakeDir;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin float vDepth;\nin float vRiver;\nin float vPxPerM;\nin vec3 vBase;\nin float vLift;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{PATCH_GLSL}\n{RIVER_WATER_GLSL}\n{SEA_WAVE_GLSL}\n{SEA_TILES_GLSL}\n{}",
        sea_head(tiles),
        r#"
void main() {
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 N0 = normalize(vNormal);
  vec3 camUp = uPlanetUpTime.xyz;
  float camAltKm = uCamPosAlt.w;
  float timeSec = uPlanetUpTime.w;
  vec3 sunDir = uSunDirInt.xyz;
  float sunInt = uSunDirInt.w;
  float mobile = uOriginModMobile.w;

  vec3 roKm = (camAltKm > 50000.0)
    ? (normalize(vNormal) * ATMO_RE)
    : (camUp * (ATMO_RE + camAltKm) + (vWorld - uCamPosAlt.xyz) * 0.001);
  float rKm = length(roKm);
  vec3 up = roKm / max(rKm, 1e-4);
  vec3 detailP = vBase + uOriginModMobile.xyz;
  float sea = max(vDepth, 0.0);
  // River water spreads out over the mouth: no swell, breakers or sandy shallows until it has mixed with the sea
  float calm = smoothstep(0.02, 0.34, vRiver);

  if (camAltKm < 0.002) {
    vec3 faceN = cross(dFdx(vWorld), dFdy(vWorld));
    float fnLen = length(faceN);
    if (fnLen > 1e-9 && abs(dot(faceN / fnLen, up)) < 0.5) discard;
  }

  float dpMin = min(length(dFdx(detailP)), length(dFdy(detailP)));
  float dpMax = max(length(dFdx(detailP)), length(dFdy(detailP)));
  float viewCos = max(abs(dot(N0, V)), 0.12);
  float pxFoot = vPxPerM / viewCos;
  float wMacro = 1.0 - smoothstep(46.0, 140.0, pxFoot);
  float wSwell = 1.0 - smoothstep(18.0, 62.0, pxFoot);
  float wMid   = 1.0 - smoothstep(7.0, 24.0, pxFoot);
  float wFine  = 1.0 - smoothstep(2.2, 8.0, pxFoot);

  vec3 N = N0;
  float waveCrest = 0.0;
  float windPatch = 0.5;
  float unresolvedVar = 0.25;
  float crestFoam = 0.0;

  vec2 patchUv;
  float worked = (camAltKm < 0.4) ? shoreShare(vBase, vDepth, patchUv) : 0.0;
  vec4 nearWater = (worked > 0.0) ? texture(uPatchWater, patchUv) : vec4(0.0);
#ifdef SEA_TILES
  float wind = uSeaPlane[1].w;
  vec3 g = vec3(0.0);
  float bumps = 0.0, ripple = 0.0;
  {
    vec3 foam = vec3(0.0);
    // Gusts
    if (wMacro > 0.001) windPatch = mix(0.5, smoothstep(0.24, 0.76, pNoise3Grad(detailP * (1.0 / 256.0) + uSeaPlane[0].xyz * (timeSec * 0.02), 16.0).x), wMacro);
    vec3 grown = seaGrown(vDepth, vRiver) * mix(0.82, 1.18, windPatch);
    // Long waves are worked out near the shore
    grown.xy *= vec2(1.0 - worked, 1.0 - 0.75 * worked);
    g += (uPatch[0].xyz * nearWater.x + uPatch[1].xyz * nearWater.y) * worked;
    for (int c = 0; c < 3; c++) {
      for (int p = 0; p < 2; p++) {
        float share = uSeaPlane[p * 2].w;
        if (share <= 0.0) continue;
        vec4 s = texture(uSeaSlope, seaSpot(p, c, vBase));
        float a = share * grown[c];
        g += (uSeaPlane[p * 2].xyz * s.x + uSeaPlane[p * 2 + 1].xyz * s.y) * a;
        bumps += max(s.z - dot(s.xy, s.xy), 0.0) * a * a;
        foam[c] += s.w * a;
        if (c == 2) ripple += (s.x + s.y) * share;
      }
    }
    float near = 1.0 - smoothstep(500.0, 1600.0, distance(uCamPosAlt.xyz, vWorld));
    g -= N0 * dot(g, N0);
    N = normalize(N0 - g);
    // What we see never faces away from us
    N = normalize(N + V * max(0.04 - dot(N, V), 0.0));
    // Ripples too small for the tiles
    bumps += (0.003 + 0.0025 * wind * mix(0.4, 1.6, windPatch)) * (1.0 - 0.7 * calm);
    float top = clamp(vLift / (0.12 * wind), -1.0, 1.0) * near;
    waveCrest = max(top, 0.0) * 0.45;
    // Short waves break where they ride on the crest of a long one
    crestFoam = clamp(foam.x + foam.y * (0.55 + 0.75 * top) + foam.z * 0.4 * max(top, 0.0), 0.0, 1.0) * mix(0.15, 1.5, windPatch);
    // A gale tears the foam into long threads downwind
    float gale = smoothstep(15.0, 24.0, wind) * (1.0 - calm) * wMid * grown.x;
    if (gale > 0.01) {
      vec2 q = seaSpot(0, 0, vBase).xy;
      float thread = pNoise3Grad(vec3(q * vec2(16.0, 256.0), 0.5), 16.0).x * 0.6 + pNoise3Grad(vec3(q * vec2(32.0, 576.0), 7.5), 64.0).x * 0.4;
      crestFoam = max(crestFoam, gale * 0.62 * smoothstep(0.52, 0.80, thread + 0.10 * top + 0.08 * (windPatch - 0.5)));
    }
    crestFoam = min(crestFoam, 1.0);
  }
#else
  if (wMacro > 0.001) {
    vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 east = normalize(cross(refA, up));
    vec3 north = cross(up, east);
    vec3 windDir = normalize(east * 0.82 + north * 0.57);
    vec3 crossDir = normalize(cross(up, windDir));

    vec4 gBig = pNoise3Grad(detailP * (1.0 / 512.0) + windDir * (timeSec * 0.012), 8.0);
    vec4 gMed = pNoise3Grad(detailP * (1.0 / 128.0) + windDir * (timeSec * 0.025) + crossDir * 3.7, 32.0);
    windPatch = smoothstep(0.18, 0.84, gBig.x * 0.62 + gMed.x * 0.38);

    vec3 warp = gBig.yzw * 18.0 + gMed.yzw * 7.5;
    warp -= up * dot(warp, up);
    vec3 wp = detailP + warp;

    float gustAmp = mix(0.28, 1.22, windPatch) * clamp(sea / 16.0, 0.10, 1.0) * (1.0 - 0.6 * calm);
    vec3 g = vec3(0.0);
    float sw1 = dot(wp, windDir) * (6.2831853 / 220.0) - timeSec * 0.55 + gBig.x * 2.8;
    float e1 = exp(sin(sw1) - 1.0);
    g += windDir * (cos(sw1) * e1 * 0.14 * wMacro * (0.55 + 0.45 * gustAmp));
    waveCrest += e1 * 0.34 * wMacro * gustAmp;

    if (wSwell > 0.001) {
      vec4 o1 = pNoise3Grad(wp * (1.0 / 64.0) + windDir * (timeSec * 0.09) + vec3(1.3, 4.7, 2.1), 64.0);
      g += o1.yzw * (0.28 * wSwell * gustAmp);
      waveCrest += smoothstep(0.45, 0.85, o1.x) * 0.24 * wSwell * gustAmp;
    }
    if (wMid > 0.001) {
      vec4 o2 = pNoise3Grad(wp * (1.0 / 24.0) - windDir * (timeSec * 0.15) + vec3(7.1, 2.3, 5.9), 170.0);
      g += o2.yzw * (0.26 * wMid * gustAmp);
      waveCrest += smoothstep(0.48, 0.88, o2.x) * 0.18 * wMid * gustAmp;
    }
    if (wFine > 0.001 && mobile < 0.5) {
      vec4 o3 = pNoise3Grad(detailP * (1.0 / 8.0) + windDir * (timeSec * 0.24) + vec3(3.9, 8.2, 1.4), 512.0);
      g += o3.yzw * (0.20 * wFine * gustAmp);
    }

    // Analytic swell normals (same waves that displace the mesh) + horizontal folding for whitecaps
    float fold = 0.0;
    for (int i = 0; i < 8; i++) {
      float vis = 1.0 - smoothstep(0.10, 0.34, pxFoot / WAVE_LEN[i]);
      if (vis <= 0.0) continue;
      float a = WAVE_AMP[i] * vis * shoal(WAVE_LEN[i], vDepth) * (1.0 - 0.85 * vRiver) * mix(0.75, 1.25, windPatch);
      float ph = dot(uWave[i].xyz, detailP) - uWave[i].w;
      g -= uWave[i].xyz * (a * sin(ph) * 1.45);
      fold += length(uWave[i].xyz) * a * cos(ph);
    }
    crestFoam = smoothstep(0.17, 0.34, fold * mix(0.8, 1.3, windPatch)) * wMid;
    waveCrest += max(fold, 0.0) * 1.2;

    unresolvedVar = ((1.0 - wMid) * 0.28 + (1.0 - wFine) * 0.42) * gustAmp;
    g -= N0 * dot(g, N0);
    float gLen = length(g);
    if (gLen > 0.46) g *= (0.46 / gLen);
    N = normalize(N0 - g * 0.68);
  }
#endif

  float sunH = dot(up, sunDir);
  float planetLit = (atmoRaySphere(roKm, sunDir, ATMO_RE - 0.08).x > 0.0) ? 0.0 : 1.0;
  vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
  vec3 sunIrrad = sunTrans * sunInt * 0.135;
#ifdef SEA_TILES
  // Thick clouds take most of the sun
  float gloom = uSeaPlane[3].w * (1.0 - smoothstep(1.0, 6.0, camAltKm));
  sunIrrad *= 1.0 - 0.72 * gloom;
#endif
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * sunInt;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);

  if (!gl_FrontFacing) {
    float cosUp = max(dot(-N, V), 0.0);
    float snell = smoothstep(0.56, 0.74, cosUp);
    vec3 refrDir = normalize(-V + N * 0.24);
    if (dot(refrDir, up) < 0.02) refrDir = normalize(refrDir + up * (0.02 - dot(refrDir, up)));
    vec3 refrSky = (camAltKm < 90.0) ? textureLod(uSkyViewLut, skyDirToUv(refrDir, camUp, sunDir), 0.0).rgb : skyMs * 0.55;
    vec3 windowCol = (refrSky * vec3(0.62, 0.92, 1.0) + sunIrrad * pow(max(dot(-V, sunDir), 0.0), 20.0) * 2.8) * (0.20 + 0.80 * dayAmt);
    vec3 tirCol = vec3(0.012, 0.085, 0.125) * (sunIrrad * max(sunH, 0.05) * 0.45 + max(skyMs * 0.35, vec3(0.003)) * dayAmt);
    fragColor = vec4(max(mix(tirCol, windowCol, snell), vec3(0.0)), 0.0);
    return;
  }

  vec3 ultraShallow = vec3(0.085, 0.36, 0.35);
  vec3 midTeal      = vec3(0.016, 0.115, 0.160);
  vec3 deepSapphire = mix(vec3(0.0025, 0.015, 0.052), vec3(0.0055, 0.026, 0.068), windPatch * 0.45);
  vec3 bodyAlbedo = mix(mix(ultraShallow, midTeal, 1.0 - exp(-sea / 10.0)), deepSapphire, 1.0 - exp(-sea / 58.0));

  bodyAlbedo = mix(bodyAlbedo, midTeal, calm * exp(-sea / 40.0));
  // Tropical shallows glow turquoise over the white sand
  float seaWarm = 1.0 - pow(abs(asin(clamp(up.y, -1.0, 1.0))) / 1.5707963, 1.35) * 1.13;
  bodyAlbedo = mix(bodyAlbedo, vec3(0.045, 0.42, 0.44), smoothstep(0.64, 0.76, seaWarm) * exp(-sea / 13.0) * (1.0 - calm) * 0.75);

#ifdef SEA_TILES
  bodyAlbedo = mix(bodyAlbedo, vec3(0.020, 0.044, 0.050) + vec3(0.012, 0.045, 0.043) * waveCrest, 0.75 * gloom);
#endif
  float ndl = max(dot(N0, sunDir), 0.0);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, timeSec, uFlags.y, camAltKm);
  float sunVis = ((ndl > 0.001) ? sampleSunShadow(vWorld, N0, sunDir) : 1.0) * cloudVis;
  vec3 waterCol = bodyAlbedo * (sunIrrad * ndl * sunVis + max(skyMs * 0.50, vec3(0.002, 0.004, 0.009)) * (0.06 + 0.94 * dayAmt) + nightLight(N0, dayAmt));

  float backScatter = pow(clamp(dot(V, -sunDir + N * 0.45), 0.0, 1.0), 3.0);
  waterCol += vec3(0.02, 0.24, 0.22) * clamp(waveCrest * 1.4, 0.0, 1.0) * (0.35 + 0.65 * backScatter) * sunIrrad * sunVis * 0.55;

  float ndv = max(dot(N, V), 0.001);
#ifdef SEA_TILES
  // Rough water seen at a low angle: the facets that face us mirror less, and higher sky
  float sigma = sqrt(bumps);
  float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0 * exp(-2.69 * sigma)) / (1.0 + 22.7 * pow(sigma, 1.5));
  vec3 R = normalize(reflect(-V, N) + up * (1.3 * sigma * (1.0 - ndv)));
#else
  float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
  vec3 R = reflect(-V, N);
#endif
  if (dot(R, up) < 0.02) R = normalize(R + up * (0.02 - dot(R, up)));
  vec3 envRefl = (camAltKm < 90.0) ? textureLod(uSkyViewLut, skyDirToUv(R, camUp, sunDir), 0.0).rgb : skyMs * 0.42;
#ifdef SEA_TILES
  if (uFlags.y > 0.5 && camAltKm < 1.0) {
    // The clouds are mirrored too
    vec3 pKm = roKm + R * min(CLOUD_MAP_H / max(dot(R, up), 0.05), 30.0) - uPlanetUpTime.xyz * (ATMO_RE + CLOUD_MAP_H);
    vec2 spot = vec2(dot(pKm, uAirX.xyz), dot(pKm, uAirZ.xyz)) / (2.0 * CLOUD_MAP_KM);
    float cov = textureLod(uCloudMap, spot + 0.5, 1.5).g * smoothstep(0.5, 0.4, max(abs(spot.x), abs(spot.y))) * (1.0 - smoothstep(0.5, 1.0, camAltKm));
    vec3 cloudy = vec3(0.97, 0.99, 1.03) * (dot(sunIrrad, vec3(0.3, 0.5, 0.2)) * (0.10 + 0.25 * pow(max(dot(R, sunDir), 0.0), 4.0)) + dot(skyMs, vec3(0.3, 0.5, 0.2)) * 0.42);
    envRefl = mix(envRefl, cloudy, cov * 0.85);
  }
#endif

  // Glow of the sky at night, and the moon
  envRefl += nightLight(up, dayAmt) * (1.0 - smoothstep(20.0, 90.0, camAltKm)) * 1.1;
  vec3 H = normalize(sunDir + V);
  float ndh = max(dot(N, H), 0.0);
#ifdef SEA_TILES
  float a2 = clamp(bumps, 0.0008, 0.2);
#else
  float rough = clamp(0.065 + unresolvedVar * 0.24 + windPatch * 0.04, 0.05, 0.48);
  float a2 = rough * rough * rough * rough;
#endif
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / max(ATMO_PI * denom * denom, 1e-5);
  vec3 sunGlitter = sunIrrad * D * fresnel * ndl * sunVis * 0.26;
  if (dayAmt < 0.98 && camAltKm < 60.0) {
    float mh = max(dot(N, normalize(uMoon.xyz + V)), 0.0), md = mh * mh * (a2 - 1.0) + 1.0;
    sunGlitter += vec3(0.050, 0.058, 0.072) * a2 / max(ATMO_PI * md * md, 1e-5) * fresnel * smoothstep(0.0, 0.12, dot(up, uMoon.xyz)) * (1.0 - dayAmt) * (1.0 - smoothstep(20.0, 60.0, camAltKm));
  }

  vec3 col = mix(waterCol, envRefl, fresnel * 0.88) + sunGlitter;
  vec3 foamLit = vec3(0.90, 0.94, 0.96) * (sunIrrad * ndl * sunVis + skyMs * 0.45 + nightLight(N0, dayAmt));
  // Share of what lies under the surface that comes through it; the blending adds that
  float clear = 0.0;
  // How much water there is at the very edge of the sheet that runs up the beach: it ends in tongues, not along the mesh
  float sheet = 1.0;

  float shoreVis = (1.0 - smoothstep(3.0, 14.0, pxFoot)) * (1.0 - calm);
  if (shoreVis > 0.0 && vDepth < 14.0) {
    // Column of water actually standing over the sand right now
    float film = vDepth + ((vLift != 0.0) ? vLift : swashUp(detailP, timeSec) * (1.0 - smoothstep(0.4, 2.6, vDepth)));
    film = mix(film, nearWater.w, worked);
    // Clear shallows: what lies on the bottom shows through. The way through the water is longer at a low angle
    float way = max(film, 0.0) * mix(1.0, 1.45, 1.0 - ndv);
    clear = exp(-way * 0.150) * (1.0 - smoothstep(7.0, 14.0, vDepth)) * shoreVis;
    col = waterCol * (1.0 - clear) * (1.0 - fresnel) + envRefl * fresnel * 0.88 + sunGlitter;
    clear *= 1.0 - fresnel;

    // Bubble lace: cellular breakup at two scales, dissolving as the sheet drains
    float n1 = pNoise3Grad(detailP * (1.0 / 4.0) + vec3(timeSec * 0.05), 1024.0).x;
    float n2 = pNoise3Grad(detailP * 1.0 - vec3(timeSec * 0.09), 4096.0).x;
    float rag = pNoise3Grad(detailP * 0.5, 2048.0).x * 0.6 + pNoise3Grad(detailP * 4.0, 16384.0).x * 0.4;
    sheet = mix(1.0, smoothstep(0.0, 0.045, film - 0.16 * rag + 0.02), (1.0 - smoothstep(0.3, 1.2, vDepth)) * (1.0 - smoothstep(0.5, 2.5, pxFoot)));
    float lace = mix(0.55, 1.0 - abs(n1 * 0.6 + n2 * 0.4 - 0.5) * 2.0, 1.0 - smoothstep(0.35, 2.5, pxFoot));

    // Breaker lines roll shoreward: phase advances toward shallower water, irregular along the shore
    float along = pNoise3Grad(detailP * (1.0 / 64.0), 64.0).x * 9.0;
    float ph = sqrt(max(vDepth, 0.0)) * 7.2 + timeSec * 0.72 + along + n1 * 0.9;
    float saw = fract(ph / 6.2831853);
    float breaker = smoothstep(0.0, 0.07, saw) * exp(-saw * 5.5) * smoothstep(0.05, 0.5, vDepth) * (1.0 - smoothstep(2.2, 5.0, vDepth)) * (1.0 - worked);
    float edge = (1.0 - smoothstep(0.01, 0.13, abs(film - 0.05))) * smoothstep(0.10, 0.60, lace + 0.15);
    float wash = (1.0 - smoothstep(0.0, 1.1, film)) * 0.55;
    float foam = max(breaker * smoothstep(0.18, 0.55, lace) * 1.25, max(edge, wash * smoothstep(0.45, 0.85, lace) * (1.0 - worked)));
    if (worked > 0.0) {
      // Bores and what they leave behind, as they were worked out
      vec3 e1 = uPatch[0].xyz, e2 = uPatch[1].xyz;
      vec2 q = vec2(dot(detailP, e1), dot(detailP, e2));
      float net = texture(uRipple, q / 11.7).w * 0.45 + texture(uRipple, q.yx / 4.1).w * 0.55, f = nearWater.z;
      foam = max(foam, worked * smoothstep(0.98 - 0.70 * f, 1.18 - 0.60 * f, net * 0.75 + n1 * 0.25 + 0.18) * smoothstep(0.02, 0.2, f)
        // Where the sheet is thin its bubbles burst: holes, and a denser line at the front
        * mix(1.0, 0.30 + 0.70 * smoothstep(0.42, 0.62, net * 0.6 + rag * 0.4), 1.0 - smoothstep(0.10, 0.55, film)));
    }
    // Froth has relief: thick clots stay white, thin sheets let the water tint through
    vec3 froth = foamLit * mix(vec3(0.62, 0.74, 0.76), vec3(1.0), smoothstep(0.30, 0.85, n2 * 0.6 + n1 * 0.4));
    col = mix(col, froth, clamp(foam, 0.0, 0.94) * shoreVis);
    clear *= 1.0 - clamp(foam, 0.0, 0.94) * shoreVis;
  }
  if (uWake.w > 1.0) {
    // Wake of the player's ship: churned water behind the stern, and a wave to either side of it
    vec3 q = vWorld - uWake.xyz;
    float back = -dot(q, uWakeDir.xyz), way = back - 6.0;
    float sideW = dot(q, normalize(cross(uWakeDir.xyz, up))) + 0.5 * uWakeDir.w * back * abs(back);
    float power = min(uWake.w / 16.0, 1.0);
    if (back > -8.0 && back < 260.0 && abs(sideW) < 70.0) {
      float n = pNoise3Grad(detailP * 0.5 + vec3(timeSec * 0.12), 2048.0).x * 0.6 + pNoise3Grad(detailP * 1.0, 4096.0).x * 0.4;
      float mid = step(0.0, way) * (1.0 - smoothstep(1.5 + way * 0.03, 2.6 + way * 0.06, abs(sideW))) * exp(-max(way, 0.0) / 55.0);
      float arm = abs(sideW) - (0.4 + max(back + 8.0, 0.0) * 0.26), wide = 0.45 + max(back, 0.0) * 0.022;
      float arms = exp(-arm * arm / (wide * wide)) * exp(-max(back, 0.0) / 48.0) * 0.8;
      float churn = max(mid, arms) * power;
      float white = clamp(churn * smoothstep(0.66 - churn * 0.42, 0.98 - churn * 0.30, n + 0.10), 0.0, 0.86);
      col = mix(col, foamLit, white);
      clear *= 1.0 - white;
      crestFoam = max(crestFoam, churn * 0.5);
    }
  }
  clear *= 1.0 - crestFoam;
  float broken = crestFoam;
  if (crestFoam > 0.01) {
    float cn = pNoise3Grad(detailP * (1.0 / 4.0) + vec3(timeSec * 0.07), 1024.0).x * 0.6 + pNoise3Grad(detailP * 1.0, 4096.0).x * 0.4;
#ifdef SEA_TILES
    // Dense where it has just broken, then lace, then streaks
    float lace = smoothstep(0.66 - 0.49 * crestFoam, 0.97 - 0.48 * crestFoam, cn + ripple * 1.8) * smoothstep(0.0, 0.25, crestFoam);
    broken = lace;
    vec3 froth = foamLit * mix(vec3(0.60, 0.72, 0.76), vec3(1.0), lace);
    col = mix(col, froth, mix(lace, crestFoam * 0.7, smoothstep(0.7, 3.5, pxFoot)) * 0.92);
#else
    col = mix(col, foamLit, crestFoam * smoothstep(0.44, 0.72, cn) * 0.80);
#endif
  }

  float nightSea = 1.0 - smoothstep(-0.10, 0.02, sunH);
  if (nightSea > 0.01 && seaWarm > 0.6) {
    // Sea sparkle: plankton lights up where the water breaks
    float stir = clamp(broken + ((vDepth < 4.0) ? (1.0 - smoothstep(0.2, 3.5, vDepth)) * shoreVis * 0.7 * smoothstep(0.55, 0.80, ripple + 0.5 * broken + 0.35 * windPatch) : 0.0), 0.0, 1.0);
    col += vec3(0.02, 0.32, 0.55) * stir * nightSea * smoothstep(0.6, 0.72, seaWarm) * (0.25 + 0.75 * windPatch);
  }
  col *= sheet;
  clear = mix(1.0, clear, sheet);
  // Pack ice: floes with leads between them, closing up towards the pole
  float iceCover = smoothstep(0.13, -0.03, seaWarm);
  if (iceCover > 0.01) {
    vec3 eastI = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up));
    vec2 ip = vec2(dot(detailP, eastI), dot(detailP, cross(up, eastI)));
    float seen = 1.0 - smoothstep(9.0, 40.0, pxFoot);
    float ice = 0.0, rimI = 0.0;
    for (int k = 0; k < 2 && seen > 0.01; k++) {
      vec2 p = ip / (k == 0 ? 46.0 : 13.0) + float(k) * 7.3;
      vec2 c = floor(p), f = p - c;
      float a = 9.0, b = 9.0, id = 0.0;
      for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        vec2 o = vec2(float(x), float(y)), q = c + o;
        vec2 j = fract(sin(vec2(dot(q, vec2(127.1, 311.7)), dot(q, vec2(269.5, 183.3)))) * 43758.5453);
        float d = length(o + 0.15 + 0.7 * j - f);
        if (d < a) { b = a; a = d; id = j.x; } else b = min(b, d);
      }
      float gap = b - a;
      float here = step(id, iceCover * (k == 0 ? 0.92 : 0.6));
      float m = here * smoothstep(0.06, 0.10, gap);
      if (m > ice) { ice = m; rimI = 1.0 - smoothstep(0.10, 0.20, gap); }
    }
    ice = mix(iceCover * 0.75, ice, seen);
    vec3 iceCol = mix(vec3(0.84, 0.88, 0.92), vec3(0.42, 0.66, 0.76), rimI * 0.7);
    col = mix(col, iceCol * (sunIrrad * max(dot(up, sunDir), 0.0) * sunVis + skyMs * 0.45 + nightLight(N0, dayAmt)), ice);
    clear *= 1.0 - ice;
  }

  // At the waterline this is exactly the river the terrain draws; it dissolves into the sea over the deepening channel
  float mixN = (wMacro > 0.001 && calm > 0.0) ? pNoise3Grad(detailP * (1.0 / 64.0), 64.0).x - 0.5 : 0.0;
  float plume = calm * (1.0 - smoothstep(6.0, 58.0, sea + mixN * 14.0 * smoothstep(0.5, 6.0, sea)));
  if (plume > 0.005) {
    // Same ripple fade as the terrain uses for its rivers
    float dist = distance(uCamPosAlt.xyz, vWorld);
    float pxM = mix(mix(dpMin * 1.30, dpMax * 0.68, 0.50), dpMax * 1.10, 1.0 - smoothstep(0.06, 0.36, max(dot(N0, V), 0.0)));
    float w16r = (1.0 - smoothstep(3200.0, 24000.0, dist)) * smoothstep(12.0, 3.0, pxM);
    float w4r = (1.0 - smoothstep(550.0, 4200.0, dist)) * smoothstep(3.2, 0.7, pxM);
    col = mix(col, riverWater(detailP, up, V, 0.0, w16r, w4r, sunVis, sunIrrad, skyMs, dayAmt, vec4(0.0), 30.0, vec3(0.0), vec4(0.0), 0.0), plume);
    clear *= 1.0 - plume;
  }

  float cloudKm = distance(uCamPosAlt.xyz, vWorld) * 0.001, spaceCloudW = uFlags.y * cloudsAfar(cloudKm, camAltKm);
  if (spaceCloudW > 0.01) {
    vec2 cov = orbitalClouds(up, timeSec, uAirInfo.w, cloudKm);
    vec3 cloudCol = vec3(0.95, 0.97, 1.0) * (sunIrrad * max(dot(up, sunDir), 0.0) * 1.1 + skyMs * 0.35 * dayAmt);
    col = mix(col, cloudCol * cov.y, cov.x * spaceCloudW * 0.88);
  }

  fragColor = vec4(max(col, vec3(0.0)), clear);
}
"#
    )
}

pub fn moon_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vColor;\nin vec4 vBiome;\nin vec4 vFeature;\nin float vPxPerM;\n\
         out vec4 fragColor;\n\
         {PERIODIC_NOISE_GLSL}\n{}",
        r#"
// Lattices that lie askew to each other and yet close after 4096 m; seven times as fine
const mat3 mSkewA = mat3(2.0, 3.0, 6.0, 3.0, -6.0, 2.0, 6.0, 2.0, -3.0);
const mat3 mSkewB = mat3(6.0, -3.0, 2.0, 2.0, 6.0, 3.0, -3.0, -2.0, 6.0);
vec4 mSkewed(mat3 m, vec3 dp, float k, float period) {
  vec4 n = pNoise3Grad(m * dp * k, period);
  return vec4(n.x, (n.yzw * m) * (1.0 / 7.0));
}

vec3 mHash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

// Continuous 3D spherical orbital crater normal + rim layer (100% LOD-independent, Earth-to-Moon orbit!)
void evalOrbitalCraterLayer(vec3 p, float freq, float strength, float pxPerM, inout vec3 gradOut, inout float rimOut) {
  float cellM = 1737000.0 / freq;
  float nyq = 1.0 - smoothstep(cellM * 0.08, cellM * 0.35, pxPerM);
  if (nyq <= 0.005) return;

  vec3 q = p * freq;
  vec3 i = floor(q);
  vec3 f = fract(q);
  for (int dz = -1; dz <= 1; dz++) {
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        vec3 off = vec3(float(dx), float(dy), float(dz));
        vec3 cell = i + off;
        vec3 h = mHash33(cell);
        if (h.x > 0.58) continue;
        vec3 center = off + 0.18 + 0.64 * h;
        vec3 diff = f - center;
        float dist = length(diff);
        float rad = mix(0.16, 0.44, h.y * h.y);
        if (dist >= rad * 1.45 || dist < 1e-4) continue;
        float r = dist / rad;
        float dBowl = smoothstep(0.50, 0.95, r) * (1.0 - smoothstep(0.92, 1.05, r)) * 2.2;
        float dRim  = -exp(-pow((r - 1.02) / 0.18, 2.0)) * ((r - 1.02) / 0.18) * 0.95;
        float slope = (dBowl + dRim) * strength * nyq * (0.55 + 0.45 * h.z);
        gradOut += (diff / dist) * slope;
        rimOut += (exp(-pow((r - 1.0) / 0.16, 2.0)) * 0.16 - (1.0 - smoothstep(0.0, 0.82, r)) * 0.10) * nyq;
      }
    }
  }
}

// 4096m-periodic 3D Voronoi distance field for crisp close-up lunar micro-craters (256m / 32m / 4m)
vec4 mVoroDist(vec3 p, float period, out float rnd) {
  vec3 base = floor(p);
  float best = 1e20;
  vec3 bd = vec3(0.0, 0.0, 1.0);
  vec3 bc = base;
  for (int k = -1; k <= 1; ++k) {
    for (int j = -1; j <= 1; ++j) {
      for (int i = -1; i <= 1; ++i) {
        vec3 cell = base + vec3(float(i), float(j), float(k));
        vec3 cc = mod(cell, period);
        vec3 h = mHash33(cc);
        vec3 fp = cell + h;
        vec3 d = p - fp;
        float dd = dot(d, d);
        if (dd < best) {
          best = dd;
          bd = d;
          bc = cell;
        }
      }
    }
  }
  float r = sqrt(best);
  rnd = pHash3(mod(bc, period) + vec3(53.1, 11.7, 91.3));
  return vec4(r, bd / max(r, 1e-5));
}

// Analytic parabolic crater bowl + raised rim profile: returns vec2(height, dHeight/dr)
vec2 mCraterProfile(float r, float R, float D, float H) {
  // Worn round: neither the foot of the wall nor the rim has an edge
  float t = r / R, u = (t - 1.04) / 0.20, b = max(1.0 - t * t, 0.0), e = H * exp(-u * u);
  return vec2(e - D * b * b, (4.0 * D * t * b - 2.0 * u / 0.20 * e) / R);
}

// One octave of 4096m-periodic micro-craters: tangent-plane slope + cavity AO + bright ejecta rim halo
vec3 mCraterOctave(
  vec3 p, float period, float baseR, float depthK, float rimK,
  out float ao, out float rimGlow
) {
  float rnd;
  vec4 v = mVoroDist(p, period, rnd);
  // Natural sparse lunar crater occupancy (~58% of cells) avoids uniform "bubble-wrap" packing!
  float occ = fract(rnd * 13.71);
  if (occ > 0.58) {
    ao = 0.0;
    rimGlow = 0.0;
    return vec3(0.0);
  }
  float r = v.x;
  vec3 rad = v.yzw;
  // Power-law size distribution (many small sharp craterlets, fewer large bowls)
  float sizeRnd = fract(rnd * 3.91);
  float R = baseR * (0.26 + 0.78 * sizeRnd * sizeRnd);
  float D = R * depthK * (0.75 + 0.65 * fract(rnd * 7.13));
  float H = R * rimK;
  vec2 pr = mCraterProfile(r, R, D, H);

  float t = clamp(r / max(R, 1e-5), 0.0, 1.0);
  ao = (r < R) ? -(1.0 - t * t) : 0.0;
  float ring = exp(-pow((r - 1.08 * R) / (0.20 * R), 2.0));
  float halo = 0.22 * exp(-max(r - R, 0.0) / (0.45 * R));
  rimGlow = (ring + halo) * (0.65 + 0.55 * fract(rnd * 19.3));
  return rad * pr.y;
}

void main() {
  vec3 N0 = normalize(gl_FrontFacing ? vNormal : -vNormal);
  vec3 N = N0;
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  float dist = distance(uCamPosAlt.xyz, vWorld);
  vec3 L = uSunDirInt.xyz;
  float mobile = uOriginModMobile.w;

  // Exact Moon-centered unit sphere direction passed in vFeature.xyz (100% locked to Moon!)
  vec3 moonDir = (length(vFeature.xyz) > 0.1) ? normalize(vFeature.xyz) : N0;
  vec3 albedo = vColor;

  // Anisotropic grazing-angle screen footprint: prevents horizontal zebra jaggies when looking along the lunar horizon!
  vec3 dp = vWorld + uOriginModMobile.xyz;
  float ndv0 = max(dot(N0, V), 0.0);
  float pxMin = min(length(dFdx(dp)), length(dFdy(dp)));
  float pxMax = max(length(dFdx(dp)), length(dFdy(dp)));
  float grazeT = 1.0 - smoothstep(0.06, 0.38, ndv0);
  float pxM = max(mix(mix(pxMin * 1.35, pxMax * 0.72, 0.55), pxMax * mix(0.55, 1.20, smoothstep(60.0, 600.0, dist)), grazeT), 1e-4);
  // Geometric-mean footprint: pure pxMax erased every crater between the foreground and the horizon
  float pxOrb = max(vPxPerM, sqrt(pxMin * pxMax) * 0.90);
  float grazeNorm = 0.42 + 0.58 * smoothstep(0.02, 0.24, ndv0);
  float grazeContrast = 0.38 + 0.62 * smoothstep(0.02, 0.24, ndv0);

  // 1. Orbital & long-range 3D spherical craters (visible from Earth & high orbit, seamless into surface!)
  float wOrb = smoothstep(8000.0, 48000.0, dist);
  vec3 cGrad = vec3(0.0);
  float cRim = 0.0;
  if (wOrb > 0.005) {
    evalOrbitalCraterLayer(moonDir, 10.0,  0.44 * wOrb, pxOrb, cGrad, cRim); // ~170 km basins
    evalOrbitalCraterLayer(moonDir, 36.0,  0.36 * wOrb, pxOrb, cGrad, cRim); // ~48 km craters
  }
  if (dist > 1500.0 && (mobile < 0.5 || pxOrb < 180.0)) {
    float wMidOrb = smoothstep(1500.0, 14000.0, dist);
    evalOrbitalCraterLayer(moonDir, 140.0, 0.30 * wMidOrb, pxOrb, cGrad, cRim); // ~12 km craters
  }
  if (mobile < 0.5 && dist > 600.0 && pxOrb < 45.0) {
    float wSubOrb = smoothstep(600.0, 5000.0, dist);
    evalOrbitalCraterLayer(moonDir, 540.0, 0.24 * wSubOrb, pxOrb, cGrad, cRim); // ~3.2 km craters
  }
  if (abs(cGrad.x) + abs(cGrad.y) + abs(cGrad.z) > 1e-6) {
    cGrad *= grazeNorm;
    cGrad -= N0 * dot(cGrad, N0);
    float cgLen = length(cGrad);
    if (cgLen > 0.62) cGrad *= (0.62 / cgLen);
    N = normalize(N - cGrad);
    albedo *= clamp(1.0 + cRim * grazeContrast, 0.74, 1.28);
  }

  // Broad albedo units (old dusty plains vs. fresher ejecta) break up uniform grey regolith
  float wUnit = 1.0 - smoothstep(24000.0, 110000.0, dist);
  if (wUnit > 0.002) {
    vec4 u1 = pNoise3Grad(dp * (1.0 / 1024.0), 4.0);
    float u2 = pNoise3Grad(dp * (1.0 / 256.0) + u1.yzw * 0.5, 16.0).x;
    albedo *= 1.0 + ((u1.x - 0.5) * 0.46 + (u2 - 0.5) * 0.26) * wUnit;
  }

  // 2. Precision-safe 4096m-periodic Moon-anchored micro-regolith grit (5 octaves: 64m -> 16m -> 4m -> 1.0m -> 0.25m)
  float wMacro = (1.0 - smoothstep(16000.0, 140000.0, dist)) * smoothstep(32.0, 9.0, pxM);
  float wFine  = (1.0 - smoothstep(3200.0, 28000.0, dist))   * smoothstep(9.0,  2.2, pxM);
  float wMic   = (1.0 - smoothstep(450.0, 4200.0, dist))     * smoothstep(2.4,  0.55, pxM);
  float wPeb   = (1.0 - smoothstep(120.0, mobile > 0.5 ? 520.0 : 1200.0, dist)) * smoothstep(0.75, 0.18, pxM);
  float wUltra = (1.0 - smoothstep(18.0,  mobile > 0.5 ? 110.0 : 240.0, dist))  * smoothstep(0.24, 0.06, pxM);
  float sparkle = 0.0;
  vec3 warpCrater = vec3(0.0);
  if (wMacro > 0.001) {
    vec4 n64 = pNoise3Grad(dp * (1.0 / 64.0), 64.0);
    vec3 g = n64.yzw * (0.30 * wMacro);
    float grit = (n64.x - 0.5) * 0.28 * wMacro;
    if (wFine > 0.001) {
      vec4 n16 = mSkewed(mSkewA, dp, 0.0078125, 32.0);
      g += n16.yzw * (0.30 * wFine);
      grit += (n16.x - 0.5) * 0.12 * wFine;
      warpCrater = n16.yzw * (0.10 * wFine);
    }
    if (wMic > 0.001) {
      vec4 n4 = mSkewed(mSkewB, dp, 0.03125, 128.0);
      g += n4.yzw * (0.30 * wMic);
      grit += (n4.x - 0.5) * 0.12 * wMic;
    }
    if (wPeb > 0.001) {
      vec4 n1 = mSkewed(mSkewA, dp, 0.125, 512.0);
      // Sharp basaltic pebble & fractured rock flecks
      float rockFleck = smoothstep(0.66, 0.86, n1.x) * 0.22 - smoothstep(0.34, 0.14, n1.x) * 0.24;
      g += n1.yzw * (0.46 * wPeb);
      grit += ((n1.x - 0.5) * 0.20 + rockFleck) * wPeb;
    }
    if (wUltra > 0.001) {
      vec4 n025 = mSkewed(mSkewB, dp, 0.5, 2048.0);
      g += n025.yzw * (0.52 * wUltra);
      // Clods and crumbs of the dust
      float wDust = smoothstep(0.050, 0.012, pxM);
      if (wDust > 0.001) {
        vec4 n006 = mSkewed(mSkewA, dp, 2.0, 8192.0);
        g += n006.yzw * (0.50 * wDust);
        grit += ((n006.x - 0.5) * 0.24 - smoothstep(0.34, 0.16, n006.x) * 0.22 + smoothstep(0.74, 0.90, n006.x) * 0.20) * wDust;
      }
      grit += (n025.x - 0.5) * 0.16 * wUltra;
      sparkle = pow(max(0.0, n025.x - 0.64) / 0.36, 5.5) * grazeNorm;
    }
    g *= grazeNorm;
    g -= N0 * dot(g, N0);
    // Clamp total micro-regolith slope so flat ground never flips 75 deg into harsh 1-bit black puddles!
    float gLen = length(g);
    float maxG = mix(0.58, 0.95, wUltra) * grazeNorm;
    g *= maxG / (maxG + max(gLen - maxG * 0.5, 0.0) + 1e-5);
    N = normalize(N - g);
    albedo *= clamp(1.0 + grit * grazeContrast, 0.55, 1.48);
  }

  // 3. Multi-scale 4096m-periodic 3D Voronoi micro-craters (256m -> 32m -> 6.4m, organic warped rims!)
  float wC256 = (1.0 - smoothstep(12000.0, 95000.0, dist)) * smoothstep(72.0, 18.0, pxM);
  float wC32  = (1.0 - smoothstep(1800.0, 14000.0, dist))  * smoothstep(11.0,  2.6, pxM);
  float wC6   = (1.0 - smoothstep(120.0, mobile > 0.5 ? 480.0 : 1200.0, dist)) * smoothstep(2.0, 0.45, pxM);
  float aoSum = 0.0;
  float rimSum = 0.0;
  vec3 gCrater = vec3(0.0);
  if (wC256 > 0.002) {
    float ao, rim;
    vec3 gc = mCraterOctave(dp * (1.0 / 256.0) + warpCrater * 0.35, 16.0, 0.36, 0.34, 0.072, ao, rim);
    gCrater += gc * (1.25 * wC256);
    aoSum += ao * 0.85 * wC256;
    rimSum += rim * 0.58 * wC256;
  }
  if (wC32 > 0.002) {
    float ao, rim;
    vec3 gc = mCraterOctave(dp * (1.0 / 32.0) + warpCrater * 0.55, 128.0, 0.34, 0.32, 0.068, ao, rim);
    gCrater += gc * (1.10 * wC32);
    aoSum += ao * 0.88 * wC32;
    rimSum += rim * 0.52 * wC32;
  }
  if (wC6 > 0.002) {
    float ao, rim;
    vec3 gc = mCraterOctave(dp * (1.0 / 6.4) + warpCrater * 0.40, 640.0, 0.34, 0.34, 0.075, ao, rim);
    gCrater += gc * (0.62 * wC6);
    aoSum += ao * 0.82 * wC6;
    rimSum += rim * 0.46 * wC6;
  }
  float wC1 = (1.0 - smoothstep(30.0, 110.0, dist)) * smoothstep(0.30, 0.08, pxM);
  if (wC1 > 0.002) {
    float ao, rim;
    vec3 gc = mCraterOctave(dp * (1.0 / 1.6) + warpCrater, 2560.0, 0.32, 0.30, 0.08, ao, rim);
    gCrater += gc * (0.60 * wC1);
    aoSum += ao * 0.70 * wC1;
    rimSum += rim * 0.40 * wC1;
  }
  if (abs(gCrater.x) + abs(gCrater.y) + abs(gCrater.z) > 1e-6) {
    gCrater *= grazeNorm;
    gCrater -= N0 * dot(gCrater, N0);
    float gcLen = length(gCrater);
    float maxGc = 0.95 * grazeNorm;
    if (gcLen > maxGc) gCrater *= (maxGc / gcLen);
    N = normalize(N - gCrater);
  }
  albedo *= clamp(1.0 + (aoSum * 0.42 + rimSum * 0.24) * grazeContrast, 0.48, 1.46);

  // 4. Hapke / Lommel-Seeliger dusty lunar reflectance + C-inf soft-knee micro-relief + crisp macro crater shadows!
  float ndlMacro = dot(N0, L);
  float macroLit = smoothstep(-0.02, 0.06, ndlMacro);
  // Clods stand in each other's light: far less falls into full shade than their slopes alone would say
  float ndlS = mix(ndlMacro, dot(N, L), 0.74);
  // Soft-knee micro-terminator eliminates harsh 1-bit black/white aliasing on flat sunlit regolith
  // while keeping macroscopic ridges, crater rims (sampleSunShadow) & night terminator crisp!
  float ndlSoft = 0.5 * (ndlS + sqrt(ndlS * ndlS + 0.014)) * macroLit;
  float ndl = max(ndlS, 0.0);
  float moonVis = (ndlMacro > -0.02) ? sampleSunShadow(vWorld, N0, L) : 0.0;
  float ndv = max(dot(N, V), 0.08);
  float ls = (ndlSoft / max(ndlSoft + ndv, 0.10)) * 1.42;
  float diff = mix(ndlSoft, ls, 0.36) * moonVis;
  // Subtle porous regolith multiple-scattering fill on sunlit terrain (Apollo-authentic velvety dust!)
  float regolithBounce = max(ndlMacro, 0.0) * 0.075 * moonVis;
  // Ground in the sun all round throws a little into the shadows too
  regolithBounce += 0.026 * max(dot(uPlanetUpTime.xyz, L), 0.0) * (1.0 - moonVis);
  float opp = pow(max(dot(V, L), 0.0), 10.0) * 0.26 * ndlSoft * moonVis;

  // Balanced Linear HDR sunlit regolith (preserves full micro-contrast under AgX!) + subtle cool earthshine
  vec3 col = albedo * (0.004 + (diff + regolithBounce + opp) * 1.20) + vec3(0.002, 0.003, 0.006);

  // Sunlit mineral micro-glint right up close
  if (sparkle > 0.001) {
    float lobe = pow(max(dot(reflect(-L, N), V), 0.0), 8.0);
    col += vec3(1.0, 0.98, 0.94) * sparkle * lobe * wUltra * ndl * moonVis * 0.55;
  }
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

/// Dedicated Procedural Voxel Architecture Vertex Shader (8-float vertex stride: `loc 2 = vec2(matId, voxelAo)`):
/// - Hoists atmosphere LUTs + drifting cloud shadows to vertex stage
/// - Behind-camera rejection & ZERO-shrink screen-space dithered horizon fade
/// - Strictly right-handed `(east, up, south)` frame preserving CCW outward voxel face winding!
pub fn voxel_bldg_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec2 aMatAo;\n\
         layout(location = 3) in vec4 iPosScaleXZ;\n\
         layout(location = 4) in vec4 iScaleYRotSeedKind;\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform vec4 uBldgLod;\n\
         uniform vec2 uHeroFade;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vLocal;\nout vec3 vLocalNorm;\nout vec2 vMatAo;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vSeed;\nout float vStyleZone;\nout vec2 vLodFar;\nflat out vec2 vBay;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vBay = vec2(0.0);
  vec3 toBldg = iPosScaleXZ.xyz - uCamPosAlt.xyz;
  float instDist = length(toBldg);
  if (instDist > 75.0 && dot(toBldg, uCamFwdFov.xyz) < -55.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float maxDist = min(max(uCamUpPad.w, 4000.0), 9500.0);
  float lodIn  = (uBldgLod.y > uBldgLod.x) ? smoothstep(uBldgLod.x, uBldgLod.y, instDist) : 1.0;
  float lodOut = (uBldgLod.w > uBldgLod.z) ? (1.0 - smoothstep(uBldgLod.z, uBldgLod.w, instDist)) : 1.0;
  // Negative `iPosScaleXZ.w` marks a Tier-1 Voxel instance promoted to Tier-0 Hero -> smooth IGN crossfade out!
  float isHeroFading = (iPosScaleXZ.w < 0.0) ? 1.0 : 0.0;
  float scaleXZ = abs(iPosScaleXZ.w);
  float heroFadeOut = (isHeroFading > 0.5 && uHeroFade.y > uHeroFade.x)
    ? smoothstep(uHeroFade.x, uHeroFade.y, instDist) : 1.0;
  float lodAlpha = lodIn * lodOut * heroFadeOut;
  float farAlpha = 1.0 - smoothstep(maxDist * 0.72, maxDist, instDist);
  if (lodAlpha <= 0.005 || farAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec3 up = uPlanetUpTime.xyz;
  vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, up));
  vec3 south = cross(east, up);

  float rot = iScaleYRotSeedKind.y;
  float cs = cos(rot), sn = sin(rot);
  vec3 rx = east * cs + south * sn;
  vec3 rz = -east * sn + south * cs;

  vec3 localScaled = vec3(aPos.x * scaleXZ, aPos.y * iScaleYRotSeedKind.x, aPos.z * scaleXZ);
  vec3 wPos = iPosScaleXZ.xyz + rx * localScaled.x + up * localScaled.y + rz * localScaled.z;
  // (houses are not as high as they are wide)
  vec3 slopeN = normalize(aNormal / vec3(scaleXZ, iScaleYRotSeedKind.x, scaleXZ));
  vec3 wNorm = normalize(rx * slopeN.x + up * slopeN.y + rz * slopeN.z);

  float camAltKm = uCamPosAlt.w;
  vec3 sunDir = uSunDirInt.xyz;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  // Skip expensive 3D cloud-shadow noise on distant skyline boxes (> 2.2 km) for huge vertex GPU savings!
  float cloudVis = (instDist < 2200.0) ? evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm) : 1.0;

  vWorld = wPos;
  vNormal = wNorm;
  vLocal = localScaled;
  vLocalNorm = slopeN;
  vMatAo = aMatAo;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.08 + 0.92 * dayAmt) + nightLight(normalize(vNormal), dayAmt);
  vSeed = iScaleYRotSeedKind.z;
  vStyleZone = iScaleYRotSeedKind.w;
  vLodFar = vec2(lodAlpha, farAlpha);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// Vertex Shader (positions relative to the constant attribute `aBldgCenter`) for Tier-0 High-Detail Enterable Hero Buildings (17-float stride):
/// Computes bit-for-bit identical `instDist = length(aBldgCenter - uCamPosAlt.xyz)` for complementary IGN crossfade!
pub fn hero_bldg_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec2 aMatAo;\n\
         layout(location = 3) in vec3 aLocalPos;\n\
         layout(location = 4) in vec3 aBldgCenter;\n\
         layout(location = 5) in vec3 aMeta;\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform vec2 uHeroFade;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vLocal;\nout vec3 vLocalNorm;\nout vec2 vMatAo;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vSeed;\nout float vStyleZone;\nout vec2 vLodFar;\nflat out vec2 vBay;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  float instDist = length(aBldgCenter - uCamPosAlt.xyz);
  float heroAlpha = (uHeroFade.y > uHeroFade.x)
    ? (1.0 - smoothstep(uHeroFade.x, uHeroFade.y, instDist)) : 1.0;
  if (heroAlpha <= 0.005) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec3 wPos = aBldgCenter + aPos;
  vec3 up = uPlanetUpTime.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 sunDir = uSunDirInt.xyz;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm);

  int ax = int(floor(aMeta.z + 0.5));
  // Panes carry the width of their bays: from a quarter on for an odd number of them
  float bays = fract(aMeta.z + 0.25) - 0.25;
  vBay = bays < 0.001 ? vec2(0.0) : bays < 0.25 ? vec2(bays * 50.0, 1.0) : vec2((bays - 0.25) * -50.0, 1.0);
  vec3 lNorm = (ax == 0) ? vec3(1.0, 0.0, 0.0)
             : ((ax == 1) ? vec3(-1.0, 0.0, 0.0)
             : ((ax == 2) ? vec3(0.0, 1.0, 0.0)
             : ((ax == 3) ? vec3(0.0, -1.0, 0.0)
             : ((ax == 4) ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 0.0, -1.0)))));

  vWorld = wPos;
  vNormal = normalize(aNormal);
  vLocal = aLocalPos;
  vLocalNorm = lNorm;
  vMatAo = aMatAo;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.08 + 0.92 * dayAmt) + nightLight(normalize(vNormal), dayAmt);
  vSeed = aMeta.x;
  vStyleZone = aMeta.y;
  vLodFar = vec2(heroAlpha, 1.0);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// Shadow-pass vertex shader for world-space batched Hero Buildings (casts crisp C0 shadows through open doorways & windows!).
pub fn hero_shadow_vs() -> String {
    "#version 300 es\nprecision highp float;\n\
     layout(location = 0) in vec3 aPos;\n\
     uniform mat4 uLightVP;\n\
     uniform vec3 uCellOffset;\n\
     void main() { gl_Position = uLightVP * vec4(aPos + uCellOffset, 1.0); }\n"
        .to_string()
}

/// Translucent Architectural Glass Window Shader for Tier-0 Enterable Hero Buildings (1-draw-call blended glass!).
pub fn hero_glass_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vLocal;\nin vec3 vLocalNorm;\nin vec2 vMatAo;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vSeed;\nin float vStyleZone;\nin vec2 vLodFar;\n\
         out vec4 fragColor;\n",
        town_shaders::either(town_shaders::PATTERN_GLSL, ""),
    ) + &r#"
void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  if (dot(N, V) < 0.0) N = -N;
  vec3 sunDir = uSunDirInt.xyz;
  float ndv = max(dot(N, V), 0.0);
  float fresnel = pow(1.0 - ndv, 3.5);
  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), 96.0) * max(dot(N, sunDir), 0.0) * 1.1;
  vec3 glassTint = vec3(0.28, 0.44, 0.56) * vAmbSky * 0.85;
  vec3 skyRefl = vAmbSky * (0.45 + 1.35 * fresnel);
  vec3 col = glassTint + skyRefl + vSunLit * spec;
  float alpha = clamp(0.14 + 0.34 * fresnel + min(spec * 0.25, 0.25), 0.14, 0.52) * vLodFar.x;
/*GLASS*/
  fragColor = vec4(max(col, vec3(0.0)), alpha);
}
"#
    .replace("/*GLASS*/", town_shaders::either(town_shaders::GLASS_GLSL, ""))
}

/// Forest Tree Vertex Shader (vertices as `tree_growth` has them):
/// - Hoists atmosphere LUTs + drifting cloud shadows to vertex stage (~3x faster fragment shader!)
/// - Behind-camera frustum culling + seamless Near 3D <-> Far Impostor crossfade (`uLodParams`)
/// - `uImpostor > 0.5`: one camera-facing quad textured with a photograph of the 3D tree (see `tree_impostors.rs`)
/// - Trunk, limbs and sprigs swing in the wind (`treeSway`)
pub fn tree_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec3 aUvPart;\n\
         layout(location = 3) in vec4 iPosScaleXZ;\n\
         layout(location = 4) in vec4 iScaleYRotSeedKind;\n\
         layout(location = 5) in vec4 aGive; // phase and give of the limb, give of the sprig, clump\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform float uGround;\n\
         uniform float uImpostor;\n\
         uniform float uTreeReach;\n\
         flat out vec3 vToward;\n\
         flat out vec4 vAtlas; // column, row, next row, row blend\n\
         flat out vec2 vSide; // the next column and its share\n\
         flat out float vClump;\n\
         flat out vec2 vShape; // shape and tint, as in `trees`\n\
         uniform vec4 uLodParams; // x = fadeIn0, y = fadeIn1, z = fadeOut0, w = fadeOut1 (m)\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout vec2 vUv;\nout float vPart;\nout float vHeightFrac;\nout float vSeed;\nout float vKind;\nout vec3 vLodFar;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{TREE_REACH_GLSL}\n{TREE_SWAY_GLSL}\n{}",
        r#"
void main() {
  vec3 toTree = iPosScaleXZ.xyz - uCamPosAlt.xyz;
  float instDist = length(toTree);
  // Fast behind-camera rejection (skips ~55% of off-screen forest trees before rasterization!)
  if (instDist > 45.0 && dot(toTree, uCamFwdFov.xyz) < -38.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  // Beside or above the picture
  float size = (uImpostor > 0.5 ? 1.7 : 0.75) * max(iScaleYRotSeedKind.x, iPosScaleXZ.w) + 2.0;
  vec4 mid4 = uViewProj * vec4(iPosScaleXZ.xyz + uPlanetUpTime.xyz * (0.5 * iScaleYRotSeedKind.x), 1.0);
  vec2 lens = vec2(1.0 / (uCamFwdFov.w * uCamRightAspect.w), 1.0 / uCamFwdFov.w);
  if (any(greaterThan(abs(mid4.xy), mid4.w + size * sqrt(1.0 + lens * lens)))) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  // Small trees turn flat sooner
  float lodDist = instDist * clamp(12.0 / iScaleYRotSeedKind.x, 1.0, 1.7);
  float lodIn  = (uLodParams.y > uLodParams.x) ? smoothstep(uLodParams.x, uLodParams.y, lodDist) : 1.0;
  float lodOut = (uLodParams.w > uLodParams.z) ? (1.0 - smoothstep(uLodParams.z, uLodParams.w, lodDist)) : 1.0;
  float lodAlpha = lodIn * lodOut;

  // Seed-based thinning with distance; the survivors broaden to keep the canopy closed
  float tier = fract(iScaleYRotSeedKind.z * 17.31 + 0.13);
  float treeMaxD = treeReach(tier, uTreeReach);
  float farBroadenXZ = 1.0;
  float farBroadenY = 1.0;
  if (tier >= 0.50) {
    vec3 grow = tier >= 0.88 ? vec3(10500.0, 1.25, 0.28) : tier >= 0.75 ? vec3(7500.0, 0.80, 0.18) : vec3(5600.0, 0.40, 0.08);
    float bt = smoothstep(2200.0, grow.x, instDist);
    farBroadenXZ = 1.0 + grow.y * bt;
    farBroadenY  = 1.0 + grow.z * bt;
  }
  float farAlpha = 1.0 - smoothstep(treeMaxD * 0.70, treeMaxD, instDist);
  if (lodAlpha <= 0.004 || farAlpha <= 0.004) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec3 up = uPlanetUpTime.xyz;
  vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, up));
  vec3 south = cross(east, up);

  float rot = iScaleYRotSeedKind.y;
  float cs = cos(rot), sn = sin(rot);
  vec3 rx = east * cs + south * sn;
  vec3 rz = -east * sn + south * cs;

  // Keep tree height 100% constant across mid-distance LOD transitions (ZERO shrinking/sprouting!)
  // Far surviving canopy clusters gently broaden horizontally beyond 2.2 km to maintain lush mountain forest coverage!
  vec3 localScaled = vec3(
    aPos.x * iPosScaleXZ.w * farBroadenXZ,
    aPos.y * iScaleYRotSeedKind.x * farBroadenY,
    aPos.z * iPosScaleXZ.w * farBroadenXZ
  );
  vec3 wPos = iPosScaleXZ.xyz + rx * localScaled.x + up * localScaled.y + rz * localScaled.z;
  vShape.x = floor(iScaleYRotSeedKind.w + 0.02);
  vShape.y = floor((iScaleYRotSeedKind.w - vShape.x) * 10.0 + 0.5);
  vec3 cardRight = vec3(0.0);
  vToward = vec3(0.0);
  vAtlas = vec4(0.0);
  vSide = vec2(0.0);
  vClump = aGive.w;
  if (uImpostor > 0.5) {
    float w = iPosScaleXZ.w * farBroadenXZ, h = iScaleYRotSeedKind.x * farBroadenY;
    vec3 mid = iPosScaleXZ.xyz + up * (0.5 * h);
    vToward = normalize(uCamPosAlt.xyz - mid);
    float se = clamp(dot(vToward, up), -1.0, 1.0);
    cardRight = se < 0.999 ? normalize(cross(up, vToward)) : east;
    vec3 cardUp = cross(vToward, cardRight);
    // Same framing as the photographs: `IMPOSTOR_HALF` around the middle of a tree of height 1 and width `aspect`
    float wUnit = w / IMPOSTOR_ASPECT[int(vShape.x)];
    vec2 s = (aUvPart.xy * 2.0 - 1.0) * IMPOSTOR_HALF * vec2(wUnit, mix(h, wUnit, se * se));
    wPos = mid + cardRight * s.x + cardUp * s.y;
    float e = degrees(asin(max(se, 0.0)));
    float row = e < 25.0 ? e / 25.0 : e < 50.0 ? e / 25.0 : 2.0 + (e - 50.0) / 30.0;
    row = min(row, 3.0);
    // The side that is seen from here, of the very tree that stands there close by
    float side = (atan(dot(vToward, rx), dot(vToward, rz)) - 0.4) / 1.5707963;
    float bank = floor(vShape.x / 8.0), place = vShape.x - 8.0 * bank;
    vSide = vec2(mod(floor(side) + 1.0, 4.0) + 4.0 * place, smoothstep(0.30, 0.70, fract(side)));
    float grown = 4.0 * (floor(fract(iScaleYRotSeedKind.z * 5.3) * TREE_VARIANTS) + bank * TREE_VARIANTS);
    vAtlas = vec4(mod(floor(side), 4.0) + 4.0 * place, floor(row) + grown, min(floor(row) + 1.0, 3.0) + grown, fract(row));
  }

  float hNorm = clamp(aPos.y, 0.0, 1.0);
  float timeSec = uPlanetUpTime.w;
  if (uImpostor < 0.5) {
    wPos += treeSway(iPosScaleXZ.xyz + uOriginModMobile.xyz, up, hNorm, iScaleYRotSeedKind.x, iScaleYRotSeedKind.z, vShape.x, aGive, timeSec);
  }

  // Hoist atmosphere LUTs + drifting cloud shadows to vertex stage!
  float camAltKm = uCamPosAlt.w;
  vec3 sunDir = uSunDirInt.xyz;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, timeSec, uFlags.y, camAltKm);

  vWorld = wPos;
  vNormal = uImpostor > 0.5 ? cardRight : normalize(rx * aNormal.x + up * aNormal.y + rz * aNormal.z);
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.46, vec3(0.002, 0.004, 0.008)) * (0.08 + 0.92 * dayAmt) + nightLight(normalize(vNormal), dayAmt);
  vUv = aUvPart.xy;
  vPart = aUvPart.z;
  vHeightFrac = hNorm;
  vSeed = iScaleYRotSeedKind.z;
  vKind = TREE_LOOK[int(vShape.x)] == 1.0 ? 1.0 : 0.0;
  vLodFar = vec3(lodIn, lodOut, farAlpha);
  gl_Position = uViewProj * vec4(wPos, 1.0);
  if (uImpostor > 0.5) {
    // Test depth at the front of the crown, so the flat card does not cut into the slope behind it
    vec4 q = uViewProj * vec4(wPos + vToward * (0.35 * iPosScaleXZ.w), 1.0);
    gl_Position.z = q.z / q.w * gl_Position.w;
  }
}
"#
    )
}

/// Distance at which a tree of thinning class `tier` is gone. `gpu_scatter.rs` packs by the same table.
const TREE_REACH_GLSL: &str = r#"
float treeReach(float tier, float maxDist) {
  vec4 b = tier >= 0.88 ? vec4(0.88, 0.12, 0.68, 1.00)
         : tier >= 0.75 ? vec4(0.75, 0.13, 0.48, 0.70)
         : tier >= 0.50 ? vec4(0.50, 0.25, 0.28, 0.50)
                        : vec4(0.00, 0.50, 0.14, 0.30);
  return maxDist * mix(b.z, b.w, (tier - b.x) / b.y);
}
// Photographs of the 3D trees: half the side of the square, and crown width per height of every shape
const float IMPOSTOR_HALF = 0.75;
const float TREE_VARIANTS = 3.0;
const float IMPOSTOR_ASPECT[15] = float[15](0.90, 0.58, 0.85, 1.35, 1.05, 0.90, 0.95, 0.55, 0.56, 0.24, 1.00, 0.66, 0.95, 1.30, 0.60);
// Whose leaves a shape has, as `trees::LOOK`
const float TREE_LOOK[15] = float[15](0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 1.0, 0.0, 1.0, 2.0, 5.0, 2.0);
"#;

/// The map of cloud shadows for the clouds of `clouds_fs`, which are noise.
pub fn old_cloud_map_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nin vec2 vUv;\nlayout(location = 0) out vec4 oCol;\n{FRAME_UBO_GLSL}\n{ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{}",
        r#"
void main() {
  vec3 up = uPlanetUpTime.xyz;
  vec2 m = (vUv * 2.0 - 1.0) * CLOUD_MAP_KM;
  vec3 at = up * (ATMO_RE + CLOUD_MAP_H) + uAirX.xyz * m.x + uAirZ.xyz * m.y;
  float beam = smoothstep(0.52, 0.66, cumulusBase(at + uSunDirInt.xyz * (1.0 / max(dot(up, uSunDirInt.xyz), 0.14)), uPlanetUpTime.w));
  oCol = vec4(1.0 - 0.81 * beam, smoothstep(0.42, 0.72, cumulusBase(at, uPlanetUpTime.w)), 0.0, 1.0);
}
"#
    )
}

/// Paints one layer of the leaves: a sprig or a clump of a shape, or a bark. Everything is multiplied by coverage.
pub fn tree_leaves_fs() -> String {
    "#version 300 es\nprecision highp float;\nin vec2 vUv;\nuniform int uLayer;\nlayout(location = 0) out vec4 oCol;\n".to_string() + r#"
const float SIZE = 256.0;
float h1(float n) { return fract(sin(n * 12.9898 + 4.137) * 43758.5453); }
vec4 best = vec4(0.0); // variation, tilt across and along, coverage

void lay(vec3 c, float cov) { best = vec4(mix(best.xyz, c, cov), max(best.w, cov)); }

// One blade: `len` long, `wide` its half width per length, `sharp` where it is widest
void blade(vec2 p, vec2 at, float ang, float len, float wide, float sharp, float id, float shade, float up) {
  vec2 d = vec2(cos(ang), sin(ang));
  vec2 q = (p - at) / len;
  float x = dot(q, d), y = dot(q, vec2(-d.y, d.x));
  if (x < 0.0 || x > 1.0) return;
  float w = wide * pow(max(sin(3.14159 * pow(x, sharp)), 0.0), 0.85) + 0.012;
  float cov = clamp((w - abs(y)) * len * SIZE + 0.5, 0.0, 1.0);
  if (cov <= 0.0) return;
  float vein = smoothstep(0.10, 0.0, abs(y) / wide) * 0.16;
  vec2 tilt = (vec2(h1(id + 3.7), h1(id + 8.1)) - 0.5) * 0.9 + vec2(-d.y, d.x) * sign(y) * 0.30 + vec2(0.0, up);
  lay(vec3(clamp(0.24 + 0.52 * h1(id) + shade - vein + 0.10 * x, 0.08, 1.0), clamp(tilt * 0.5 + 0.5, 0.0, 1.0)), cov);
}

void twig(vec2 p, vec2 a, vec2 b, float r) {
  vec2 d = b - a;
  float t = clamp(dot(p - a, d) / dot(d, d), 0.0, 1.0);
  float cov = clamp((r * (1.0 - 0.6 * t) - length(p - a - d * t)) * SIZE + 0.5, 0.0, 1.0);
  if (cov > 0.0) lay(vec3(0.05, 0.5, 0.5), cov);
}

// Side twigs left and right of a stem along x, each with leaves on both sides and one at its end
void sprig(vec2 p, int twigs, int leaves, float reach, float len, float wide, float spread, float sharp) {
  twig(p, vec2(0.0, 0.5), vec2(0.86, 0.5), 0.010);
  for (int k = 0; k < twigs; k++) {
    float t = (float(k) + 0.5) / float(twigs), side = (k & 1) == 0 ? 1.0 : -1.0;
    float a = side * mix(0.95, 0.35, t) + (h1(float(k) + 0.3) - 0.5) * 0.3, l = reach * (1.0 - 0.62 * t) * (0.55 + 0.45 * smoothstep(0.0, 0.25, t));
    vec2 b = vec2(0.03 + 0.80 * t, 0.5), d = vec2(cos(a), sin(a));
    twig(p, b, b + d * l, 0.006);
    for (int j = 0; j < leaves; j++) {
      float u = (float(j) + 0.8) / float(leaves), id = float(k * 31 + j * 2) + 0.7;
      for (float s = -1.0; s < 2.0; s += 2.0) {
        blade(p, b + d * l * u, a + s * spread + (h1(id + s) - 0.5) * 0.5, len * (0.75 + 0.4 * h1(id + 5.0 + s)), wide, sharp, id + s * 0.31, 0.0, 0.0);
      }
    }
    blade(p, b + d * l, a, len, wide, sharp, float(k) + 71.3, 0.08, 0.0);
  }
  blade(p, vec2(0.84, 0.5), 0.0, len, wide, sharp, 91.7, 0.10, 0.0);
}

void clump(vec2 p, int count, float len, float wide, float sharp, float hang) {
  for (int i = 0; i < count; i++) {
    float id = float(i) + 0.37, a = h1(id) * 6.28318;
    float edge = 0.80 + 0.13 * sin(a * 3.0 + 1.1) + 0.07 * sin(a * 7.0);
    float r = sqrt(h1(id + 17.0)) * edge * (0.49 - len * 0.55);
    vec2 at = 0.5 + r * vec2(cos(a), sin(a));
    float turn = mix(a + (h1(id + 29.0) - 0.5) * 2.6, -1.57 + (h1(id + 31.0) - 0.5) * 1.6, hang);
    vec2 d = vec2(cos(turn), sin(turn));
    // Later ones lie in front, in more light
    blade(p, at - d * len * 0.4, turn, len * (0.75 + 0.5 * h1(id + 41.0)), wide, sharp, id, 0.22 * float(i) / float(count) - 0.15 + 0.62 * (at.y - 0.5), (at.y - 0.5) * 1.3);
  }
}

// A shoot of spruce: needles along a stem and its side twigs, combed forwards
void needles(vec2 p) {
  float y = p.y - 0.5, side = sign(y);
  y = abs(y);
  for (int k = -1; k < 10; k++) {
    vec2 a = vec2(0.02 + 0.093 * float(k) + (side > 0.0 ? 0.0 : 0.046), 0.0), d = vec2(0.70, 0.714);
    float l = 0.50 * pow(max(1.0 - a.x, 0.0), 0.85) * (0.80 + 0.30 * h1(float(k) * 3.0 + side)) + 0.04;
    if (k < 0) { a = vec2(0.0); d = vec2(1.0, 0.0); l = 0.97; }
    vec2 q = vec2(p.x, y) - a;
    float s = dot(q, d), c = dot(q, vec2(-d.y, d.x)), id = float(k) * 5.0 + side;
    if (s < 0.0 || s > l + 0.03) continue;
    float n = (s - abs(c) * 0.8) * 72.0;
    float full = 0.031 * smoothstep(l + 0.03, l - 0.05, s) * (0.8 + 0.4 * h1(floor(n) + id));
    float cov = clamp((full - abs(c)) * SIZE + 0.5, 0.0, 1.0) * smoothstep(0.86, 0.60, abs(fract(n) - 0.5) * 2.0);
    vec2 tilt = vec2(d.y * side, -d.x) * sign(c) * 0.35 + (h1(id + 2.0) - 0.5) * 0.4;
    if (cov > 0.0) lay(vec3(clamp(0.30 + 0.35 * h1(id) + 0.30 * s / l, 0.0, 1.0), tilt * 0.5 + 0.5), cov);
    float wood = clamp((0.005 - abs(c)) * SIZE + 0.5, 0.0, 1.0) * step(s, l * 0.9);
    if (wood > 0.0) lay(vec3(0.10, 0.5, 0.5), wood);
  }
}

// Both halves of a palm frond, leaflets off a rib along x
void frond(vec2 p) {
  float y = abs(p.y - 0.5) * 2.0, side = sign(p.y - 0.5);
  float env = smoothstep(-0.02, 0.16, p.x) * (1.0 - 0.80 * smoothstep(0.50, 1.02, p.x));
  float n = (p.x - y * 0.20) * 24.0, id = floor(n) + side * 40.0;
  float tip = env * (0.62 + 0.38 * h1(id));
  float full = 0.31 * (1.0 - pow(clamp(y / tip, 0.0, 1.0), 2.0));
  float cov = clamp((full - abs(fract(n) - 0.5)) / 24.0 * SIZE + 0.5, 0.0, 1.0) * step(y, tip) * step(0.0, n);
  float fold = sign(fract(n) - 0.5);
  if (cov > 0.0) lay(vec3(clamp(0.30 + 0.40 * h1(id + 7.0) + 0.15 * y, 0.0, 1.0), 0.5 + fold * 0.20, 0.5 + (h1(id + 3.0) - 0.5) * 0.4), cov);
  float rib = clamp((0.016 * (1.1 - p.x) - abs(p.y - 0.5)) * SIZE + 0.5, 0.0, 1.0);
  if (rib > 0.0) lay(vec3(0.78, 0.5, 0.5), rib);
}

float grid(vec2 p, vec2 per) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  #define G(o) h1(dot(mod(i + o, per), vec2(1.0, 57.0)) + per.x)
  return mix(mix(G(vec2(0.0)), G(vec2(1.0, 0.0)), f.x), mix(G(vec2(0.0, 1.0)), G(vec2(1.0)), f.x), f.y);
}

// Height of the bark, seamless both ways
float bark(vec2 p, int kind) {
  float fine = grid(p * vec2(48.0, 24.0), vec2(48.0, 24.0));
  if (kind == 0) {
    // Plates between furrows that part and meet
    float bend = grid(p * vec2(5.0, 4.0), vec2(5.0, 4.0));
    float x = p.x * 9.0 + (bend - 0.5) * 1.8;
    float cut = abs(fract(x) - 0.5) * 2.0;
    float cross_ = abs(fract(p.y * 5.0 + h1(mod(floor(x), 9.0)) * 3.0 + grid(p * vec2(9.0, 5.0), vec2(9.0, 5.0)) * 0.5) - 0.5) * 2.0;
    return clamp(smoothstep(1.0, 0.45, cut) * (0.55 + 0.45 * smoothstep(1.0, 0.80, cross_)) * (0.70 + 0.45 * fine), 0.0, 1.0);
  }
  if (kind == 1) {
    // Smooth with dark cracks that run round it
    float line = grid(p * vec2(4.0, 26.0), vec2(4.0, 26.0));
    return clamp(0.80 + 0.2 * fine - 0.75 * smoothstep(0.80, 0.90, line) - 0.35 * smoothstep(0.62, 0.9, grid(p * vec2(3.0, 5.0), vec2(3.0, 5.0))), 0.0, 1.0);
  }
  if (kind == 2) {
    float ring = fract(p.y * 4.0 + 0.10 * grid(p * vec2(6.0, 4.0), vec2(6.0, 4.0)));
    return clamp(0.30 + 0.55 * ring * smoothstep(1.0, 0.86, ring) + 0.25 * fine, 0.0, 1.0);
  }
  float node = abs(fract(p.y + 0.5) - 0.5);
  return clamp(0.62 + 0.06 * fine + 0.35 * smoothstep(0.030, 0.018, node) - 0.55 * smoothstep(0.012, 0.006, node), 0.0, 1.0);
}

void main() {
  int s = uLayer;
  if (s >= 16) {
    float e = 1.0 / SIZE, h = bark(vUv, s - 16);
    vec2 g = vec2(bark(vUv + vec2(e, 0.0), s - 16), bark(vUv + vec2(0.0, e), s - 16)) - h;
    oCol = vec4(h, clamp(0.5 - g * 3.0, 0.0, 1.0), 1.0);
    return;
  }
  vec2 p = vUv;
  // The numbers first and then one call for all: a call for each kept compilers busy for ten seconds
  if (s == 0 || (s >= 3 && s <= 7)) {
    ivec2 n = ivec2(9, 3);
    vec3 q = vec3(0.38, 0.125, 0.27);
    vec2 r = vec2(0.90, 0.80);
    if (s == 3) { n = ivec2(11, 8); q = vec3(0.40, 0.060, 0.26); r = vec2(1.15, 0.90); }
    if (s == 4) { n = ivec2(5, 3); q = vec3(0.30, 0.200, 0.24); r = vec2(0.75, 1.00); }
    if (s == 5) { n = ivec2(6, 3); q = vec3(0.34, 0.190, 0.23); r = vec2(0.80, 0.90); }
    if (s == 6) { n = ivec2(5, 2); q = vec3(0.30, 0.200, 0.20); r = vec2(0.90, 1.15); }
    if (s == 7) { n = ivec2(5, 2); q = vec3(0.22, 0.380, 0.065); r = vec2(0.45, 0.75); }
    sprig(p, n.x, n.y, q.x, q.y, q.z, r.x, r.y);
  } else if (s == 1 || s == 9) needles(p);
  else if (s == 2 || s == 10) frond(p);
  else {
    int n = 210;
    vec4 q = vec4(0.085, 0.29, 0.80, 0.0);
    if (s == 11) { n = 260; q = vec4(0.075, 0.28, 0.90, 0.0); }
    if (s == 12) { n = 200; q = vec4(0.105, 0.25, 1.00, 0.0); }
    if (s == 13) { n = 230; q = vec4(0.095, 0.25, 0.90, 0.2); }
    if (s == 14) { n = 110; q = vec4(0.110, 0.22, 1.15, 0.0); }
    if (s == 15) { n = 170; q = vec4(0.200, 0.08, 0.75, 0.7); }
    clump(p, n, q.x, q.y, q.z, q.w);
  }
  oCol = vec4(best.xyz * best.w, best.w);
}
"#
}

/// How far a point of a tree is carried by the wind: the trunk leans and rocks, limbs swing on it, sprigs flutter on
/// them, each by its own row of `sway::table`. A gust reaches tree after tree as it travels.
const TREE_SWAY_GLSL: &str = r#"
uniform sampler2D uSway;
uniform vec4 uWind; // where it blows to, and m/s
const float TREE_SOFT[15] = float[15](1.0, 0.7, 1.7, 0.8, 0.6, 0.45, 0.12, 2.6, 1.5, 0.9, 1.4, 0.8, 0.8, 0.35, 2.0);
vec3 treeSway(vec3 foot, vec3 up, float h, float high, float seed, float shape, vec4 give, float t) {
  float u = uWind.w, force = min(u * u / 64.0, 2.6);
  float soft = TREE_SOFT[int(shape)] * high * 0.011 * force;
  vec3 dir = uWind.xyz, across = cross(dir, up);
  float at = (t - dot(foot, dir) / max(u, 3.0)) / 128.0 + seed * 0.011;
  vec4 trunk = textureLod(uSway, vec2(at, 0.5 / 3.0), 0.0);
  float b = soft * h * h;
  vec3 d = dir * (b * (1.2 + 0.55 * trunk.x)) + across * (b * 0.35 * trunk.z);
  if (give.y + give.z > 0.0) {
    vec4 limb = textureLod(uSway, vec2(at + give.x * 0.37 + seed * 0.61, 1.5 / 3.0), 0.0);
    vec4 twig = textureLod(uSway, vec2(at + give.x * 0.71 + give.y * 0.53 + seed * 0.23, 2.5 / 3.0), 0.0);
    d += (dir * (0.3 + 0.5 * limb.x) + across * (0.40 * limb.z) + up * (0.45 * limb.y)) * (soft * 0.85 * give.y);
    d += (up * twig.x + across * twig.z) * (give.z * high * 0.0022 * sqrt(force));
  }
  return d - up * (dot(d, d) / (2.0 * max(h * high, 1.0)));
}
"#;

/// Leaves and bark out of the pictures of `gpu_trees.rs`, shared by the 3D trees and by the photographs taken of them.
const TREE_SURFACE_GLSL: &str = r#"
uniform highp sampler2DArray uLeaves;
const bool GROWN = true;
const float TREE_VARIANTS = 3.0;
const float TREE_LOOK[15] = float[15](0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 1.0, 0.0, 1.0, 2.0, 5.0, 2.0);
float barkLayer(float shape, float seed) {
  float look = TREE_LOOK[int(shape)];
  return look == 2.0 ? 18.0 : look == 7.0 ? 19.0 : look == 6.0 || shape == 8.0 || (shape == 0.0 && seed > 0.80) ? 17.0 : 16.0;
}
void treeCard(vec2 uv, float part, float clump, float h, float seed, float kind, out float isLeaf, out float boughAo, out float leafVar, out vec2 tilt) {
  bool leafy = part > 0.15;
  float bark = barkLayer(kind, seed);
  kind = TREE_LOOK[int(kind)];
  vec2 g = fwidth(uv) * 256.0;
  float keep = kind == 2.0 ? 0.0 : kind == 1.0 || kind == 7.0 ? 0.12 : 0.24;
  vec4 s = texture(uLeaves, vec3(uv, leafy ? kind + 8.0 * step(0.5, clump) : bark));
  // Averaged leaves would thin out with distance
  if (leafy && s.a * (1.0 + keep * max(log2(max(g.x, g.y)), 0.0)) < 0.5) discard;
  s.xyz /= max(s.a, 0.01);
  isLeaf = leafy ? 1.0 : 0.0;
  boughAo = leafy ? min(part * (0.62 + 0.70 * s.x), 1.0) : 1.0;
  leafVar = s.x;
  tilt = s.yz * 2.0 - 1.0;
}

vec3 treeNormal(vec3 N, vec3 V, vec3 up, vec2 uv, float isLeaf, float leafVar, vec2 tilt) {
  N = normalize(N);
  vec3 tang = normalize(cross(up, N) + vec3(1e-4, 0.0, 0.0));
  return normalize(N + (tang * tilt.x + cross(N, tang) * tilt.y) * (isLeaf > 0.5 ? 0.62 : 0.95));
}

vec3 treeBark(vec2 uv, float seed, float conifer, float h, float shape, float rough) {
  vec3 dark = mix(vec3(0.15, 0.105, 0.074), vec3(0.27, 0.205, 0.150), seed) * (0.30 + 1.05 * rough);
  if (shape == 1.0) dark = mix(vec3(0.17, 0.110, 0.078), vec3(0.25, 0.165, 0.115), seed) * (0.35 + 0.95 * rough);
  dark = mix(dark, vec3(0.095, 0.150, 0.055), smoothstep(0.16, 0.0, h) * smoothstep(0.35, 0.75, rough) * 0.55);
  if (shape == 8.0) return mix(vec3(0.075, 0.065, 0.060), vec3(0.72, 0.70, 0.65), rough) * mix(0.60, 1.0, smoothstep(0.0, 0.12, h));
  // Pines are grey below and fox red where they branch
  if (shape == 11.0) return mix(vec3(0.20, 0.150, 0.115), vec3(0.42, 0.205, 0.095), smoothstep(0.25, 0.65, h)) * (0.35 + 0.95 * rough);
  if (shape == 12.0) return mix(vec3(0.050, 0.036, 0.026), vec3(0.150, 0.105, 0.070), rough);
  if (shape == 14.0) return mix(vec3(0.20, 0.180, 0.145), vec3(0.38, 0.35, 0.29), rough);
  if (shape == 0.0 && seed > 0.80) return mix(vec3(0.10, 0.09, 0.08), vec3(0.60, 0.57, 0.51), rough);
  if (shape == 5.0 || shape == 13.0) return mix(vec3(0.20, 0.175, 0.145), vec3(0.36, 0.33, 0.28), seed) * (0.45 + 0.75 * rough);
  if (shape == 2.0) return mix(vec3(0.17, 0.135, 0.10), vec3(0.36, 0.30, 0.235), rough);
  if (shape == 6.0) return mix(vec3(0.20, 0.155, 0.13), vec3(0.36, 0.29, 0.245), rough);
  if (shape == 7.0) return mix(vec3(0.12, 0.17, 0.06), vec3(0.34, 0.46, 0.14), rough);
  return dark;
}
"#;

/// Colour of leaves, and how trees take the light; the same for meshes, photographs and splats.
const TREE_LIGHT_GLSL: &str = r#"
vec3 treeLeaf(float seed, float kind, float tint) {
  vec3 conifer = mix(vec3(0.036, 0.118, 0.044), vec3(0.088, 0.198, 0.062), seed);
  vec3 broadleaf = mix(vec3(0.082, 0.215, 0.048), vec3(0.195, 0.315, 0.072), seed);
  vec3 goldenCrown = vec3(0.32, 0.25, 0.058);
  broadleaf = mix(broadleaf, goldenCrown, smoothstep(0.84, 0.99, seed) * 0.62);
  vec3 leaf = mix(broadleaf, conifer, kind);
  if (tint > 0.5) {
    vec3 a = vec3(0.70, 0.36, 0.44), b = vec3(0.88, 0.62, 0.68);   // blossom
    if (tint > 1.5) { a = vec3(0.46, 0.045, 0.022); b = vec3(0.66, 0.17, 0.035); }            // scarlet
    if (tint > 2.5) { a = vec3(0.58, 0.32, 0.035); b = vec3(0.74, 0.53, 0.07); }              // gold
    if (tint > 3.5) { a = vec3(0.150, 0.185, 0.095); b = vec3(0.240, 0.270, 0.150); }         // olive
    if (tint > 4.5) { a = vec3(0.030, 0.128, 0.026); b = vec3(0.085, 0.225, 0.040); }         // jungle
    if (tint > 5.5) { a = vec3(0.150, 0.175, 0.045); b = vec3(0.255, 0.250, 0.075); }         // dry
    if (tint > 6.5) { a = vec3(0.170, 0.300, 0.055); b = vec3(0.300, 0.420, 0.100); }         // fresh
    leaf = mix(a, b, seed);
  }
  return leaf;
}

vec3 treeLight(vec3 albedo, vec3 N, vec3 V, vec3 up, vec3 sunDir, float isLeaf, float kind, float tint, float h, float boughAo, float facing, float through, float sunVis, vec3 sunLit, vec3 skyLit) {
  float sunH = dot(up, sunDir);
  float ndlRaw = dot(N, sunDir);
  float ndl = clamp((ndlRaw + 0.28) / 1.28, 0.0, 1.0) * facing;
  float crownAO = clamp((0.36 + 0.64 * h) * boughAo, 0.28, 1.0);

  float backScatter = pow(max(dot(-sunDir, V), 0.0), 3.5);
  float leafTrans = isLeaf * ((GROWN ? 0.80 * through : 0.30 * max(-ndlRaw, 0.0)) + (GROWN ? 0.40 : 0.54) * backScatter * (0.45 + 0.55 * h))
                  * smoothstep(-0.04, 0.16, sunH);
  vec3 crownBounceCol = sunLit * (0.44 * (1.0 - crownAO) * sqrt(crownAO)) * kFoliageAlbedo * isLeaf;

  vec3 H = normalize(sunDir + V);
  float rough = mix(0.88, mix(0.50, 0.76, kind), isLeaf);
  float spec = pow(max(dot(N, H), 0.0), mix(34.0, 10.0, rough)) * mix(0.03, 0.20, isLeaf) * max(ndlRaw, 0.0) * sunVis;

  vec3 ambSky = skyLit * multiBounceAO(crownAO, albedo);
  return albedo * (sunLit * ndl * sunVis + ambSky)
           + albedo * (!GROWN ? kLeafTransmission : tint == 1.0 ? vec3(1.0, 0.86, 0.86) : vec3(1.18, 1.12, 0.40)) * (sunLit * leafTrans * sunVis * 0.68)
           + albedo * crownBounceCol
           + sunLit * spec;
}
"#;

/// Among leaves one look at the finest shadow map does.
const LEAF_SHADOW_GLSL: &str = r#"
float leafShadow(vec3 p, vec3 up, vec3 sunDir) {
  vec3 q = (uShadowVP[0] * vec4(p + sunDir * 0.25, 1.0)).xyz;
  vec2 e = abs(q.xy - 0.5) * 2.0;
  if (uShadowParams.x < 0.5 || uShadowRadii.w <= 0.001 || max(e.x, e.y) > 0.80 || q.z <= 0.0 || q.z >= 1.0) return sampleSunShadow(p, up, sunDir);
  return mix(1.0, texture(uShadowMap, vec4(q.xy, 0.0, q.z)), uShadowRadii.w) * leafShade(p, 0.22);
}
"#;

/// The same before trees grew: leaves cut out by noise.
const TREE_SURFACE_OLD_GLSL: &str = r#"
const bool GROWN = false;
const float TREE_VARIANTS = 3.0;
const float TREE_LOOK[15] = float[15](0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 1.0, 0.0, 1.0, 2.0, 5.0, 2.0);
void treeCard(vec2 uv, float part, float clump, float h, float seed, float kind, out float isLeaf, out float boughAo, out float leafVar, out vec2 tilt) {
  tilt = vec2(0.0);
  kind = TREE_LOOK[int(kind)];
  isLeaf = smoothstep(0.10, 0.42, part);
  boughAo = mix(1.0, clamp(part, 0.48, 1.0), isLeaf);
  leafVar = 0.5;
  if (isLeaf <= 0.1) return;
  vec2 cardP = uv * 2.0 - 1.0;
  // Detailed 3D foliage cards: crisp needle-spray fronds (conifer) vs connected fine-leaf clusters (broadleaf)!
  float n1 = nVal2(uv * 5.6 + vec2(seed * 17.3, part * 9.1));
  float n2 = nVal2(uv * 13.5 + vec2(seed * 31.7, h * 13.4));
  float n3 = nVal2(uv * 28.0 + vec2(seed * 53.1, part * 21.7));
  if (kind == 2.0) {
    // Palm frond: a rib with leaflets on both sides, tapering to the tip
    float env = 0.16 + 0.84 * smoothstep(0.0, 0.18, uv.x) * (1.0 - smoothstep(0.55, 1.0, uv.x) * 0.9);
    float y = abs(cardP.y);
    float comb = abs(fract(uv.x * 17.0 - y * 1.7) - 0.5) * 2.0;
    if (y > env * (0.86 + 0.14 * n2) || (y > 0.10 && comb > 0.74 - 0.22 * y)) discard;
    leafVar = 0.35 + 0.4 * n2 - 0.25 * smoothstep(0.12, 0.0, y);
  } else if (kind == 7.0) {
    // Bamboo: sprays of narrow blades
    float a = cardP.x * 0.5 + 0.5;
    float blade = abs(fract(cardP.y * 2.6 + a * 2.2 + n1 * 0.8) - 0.5) * 2.0;
    if (blade > 0.62 - 0.4 * abs(cardP.x) || length(cardP) > 0.98 || n2 < 0.22) discard;
    leafVar = n2 * 0.6 + n3 * 0.4;
  } else if (kind == 1.0) {
    // Feathery spruce/pine bough frond: drooping arched spine + sharp radiating needle tips!
    float archY = cardP.y + 0.28 * cardP.x * cardP.x - 0.08;
    float widthEnv = 1.0 - smoothstep(0.12, 0.96, abs(cardP.x));
    float frondRib = 1.0 - smoothstep(0.10, 0.86, abs(archY) / max(0.32 + 0.68 * widthEnv, 0.15));
    float needleSerr = 0.5 + 0.5 * sin(cardP.x * 38.0 + n2 * 3.5) * cos(archY * 30.0 + n3 * 3.0);
    float mask = frondRib * (0.62 + 0.38 * widthEnv) + (n1 * 0.24 + n2 * 0.22 + needleSerr * 0.18) - 0.56;
    if (mask < 0.0) discard;
    leafVar = n1 * 0.38 + n2 * 0.34 + n3 * 0.28;
    boughAo *= clamp(0.68 + 0.32 * smoothstep(0.0, 0.42, mask), 0.46, 1.0);
  } else {
    // Billowing broadleaf oak/birch multi-leaf cluster: crisp individual leaf edges & zero detached specks!
    float r = length(cardP * vec2(1.0, 1.06));
    float ang = atan(cardP.y, cardP.x) + seed * 6.283;
    float lobes = 0.15 * sin(ang * 5.0 + n1 * 2.4) + 0.09 * cos(ang * 11.0 + n2 * 2.8) + 0.045 * sin(ang * 21.0 + n3 * 3.0);
    float edgeLim = clamp(0.84 + lobes, 0.54, 0.96);
    float gap = n1 * 0.55 + n2 * 0.45;
    if (r > edgeLim || (r > 0.38 && r < edgeLim - 0.14 && gap < 0.23)) discard;
    leafVar = n1 * 0.36 + n2 * 0.34 + n3 * 0.30;
    boughAo *= clamp(0.66 + 0.34 * (1.0 - r * 0.48), 0.44, 1.0);
  }
}

vec3 treeNormal(vec3 N, vec3 V, vec3 up, vec2 uv, float isLeaf, float leafVar, vec2 tilt) {
  N = normalize(N);
  if (isLeaf <= 0.1) return N;
  if (dot(N, V) < 0.0) N = -N;
  vec2 cardP = uv * 2.0 - 1.0;
  vec3 tang = normalize(cross(abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N));
  vec3 bitang = cross(N, tang);
  return normalize(N + tang * (cardP.x * 0.38 + (leafVar - 0.5) * 0.52) + bitang * (cardP.y * 0.34 + (leafVar - 0.5) * 0.28));
}

vec3 treeBark(vec2 uv, float seed, float conifer, float h, float shape, float rough) {
  float barkRidge = nVal2(vec2(uv.x * 26.0 + seed * 9.0, uv.y * 5.0));
  float barkFine  = nVal2(vec2(uv.x * 52.0 + seed * 17.0, uv.y * 14.0));
  vec3 darkBark = mix(vec3(0.14, 0.098, 0.068), vec3(0.24, 0.175, 0.122), seed) * (0.58 + 0.54 * barkRidge + 0.22 * (barkFine - 0.5));
  darkBark = mix(darkBark, vec3(0.095, 0.155, 0.058), smoothstep(0.30, 0.02, h) * smoothstep(0.45, 0.80, barkRidge) * 0.45);
  float birchBand = smoothstep(0.22, 0.32, nVal2(vec2(uv.x * 4.5 + seed * 5.0, uv.y * 28.0)));
  vec3 bark = mix(darkBark, vec3(0.56, 0.53, 0.47) * (0.62 + 0.38 * birchBand), (1.0 - conifer) * (shape == 8.0 ? 1.0 : smoothstep(0.76, 0.88, seed)));
  shape = TREE_LOOK[int(shape)];
  if (shape == 2.0) bark = mix(vec3(0.30, 0.25, 0.19), vec3(0.19, 0.15, 0.11), smoothstep(0.3, 0.7, abs(fract(h * 26.0) - 0.5) * 2.0));
  if (shape == 6.0) bark = mix(vec3(0.33, 0.27, 0.23), vec3(0.24, 0.19, 0.16), barkRidge);
  if (shape == 7.0) bark = mix(vec3(0.30, 0.40, 0.12), vec3(0.16, 0.24, 0.08), step(0.93, fract(h * 13.0)));
  return bark;
}
"#;

/// Photographs one 3D tree mesh from one side, into a tile of the impostor atlas.
pub fn tree_bake_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\nlayout(location = 1) in vec3 aNormal;\nlayout(location = 2) in vec3 aUvPart;\n\
         layout(location = 5) in vec4 aGive;\n\
         uniform vec4 uBake; // azimuth, elevation (rad), kind, seed\n\
         out vec3 vNormal;\nout vec2 vUv;\nout vec3 vPartH;\n{TREE_REACH_GLSL}\n{}",
        r#"
void main() {
  float ca = cos(uBake.x), sa = sin(uBake.x), ce = cos(uBake.y), se = sin(uBake.y);
  mat3 spin = mat3(ca, 0.0, sa, 0.0, 1.0, 0.0, -sa, 0.0, ca);
  vec3 cardUp = vec3(0.0, ce, -se), toward = vec3(0.0, se, ce);
  float w = IMPOSTOR_ASPECT[int(uBake.z)];
  vec3 p = spin * (aPos * vec3(w, 1.0, w)) - vec3(0.0, 0.5, 0.0);
  vec3 n = spin * aNormal;
  vNormal = vec3(n.x, dot(n, cardUp), dot(n, toward));
  vUv = aUvPart.xy;
  vPartH = vec3(aUvPart.z, clamp(aPos.y, 0.0, 1.0), aGive.w);
  gl_Position = vec4(p.x / IMPOSTOR_HALF, dot(p, cardUp) / IMPOSTOR_HALF, 0.5 - 0.3 * dot(p, toward), 1.0);
}
"#
    )
}

pub fn tree_bake_fs(simple: bool) -> String {
    let surface = if simple { TREE_SURFACE_OLD_GLSL } else { TREE_SURFACE_GLSL };
    format!(
        "#version 300 es\nprecision highp float;\n\
         uniform vec4 uBake;\nin vec3 vNormal;\nin vec2 vUv;\nin vec3 vPartH;\n\
         layout(location = 0) out vec4 oSurf;\nlayout(location = 1) out vec4 oNormH;\n\
         #define NO_CLOUDS\n{ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{surface}\n{}",
        r#"
void main() {
  float isLeaf, boughAo, leafVar;
  vec2 tilt;
  treeCard(vUv, vPartH.x, vPartH.z, vPartH.y, uBake.w, uBake.z, isLeaf, boughAo, leafVar, tilt);
  vec3 N = treeNormal(vNormal, vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0), vUv, isLeaf, leafVar, tilt);
  oSurf = vec4(leafVar, boughAo, isLeaf, 1.0);
  oNormH = vec4(N * 0.5 + 0.5, vPartH.y);
}
"#
    )
}

/// Procedural Multi-Species Foliage & Impostor Fragment Shader:
/// - Bark trunks/branches: furrowed vertical bark grain
/// - Conifer cards (`vKind > 0.5`): feathery alpha-cutout pine needle bough sprays
/// - Broadleaf cards (`vKind <= 0.5`): organic scalloped multi-leaf cluster cards with sunlit gaps
/// - Far Impostor mode (`uImpostor > 0.5`): the same surface read back from photographs of the 3D trees
pub fn tree_fs(simple: bool) -> String {
    let surface = if simple { TREE_SURFACE_OLD_GLSL } else { TREE_SURFACE_GLSL };
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         uniform float uImpostor;\nuniform sampler2D uTreeSurf;\nuniform sampler2D uTreeNorm;\nflat in vec3 vToward;\nflat in vec4 vAtlas;\nflat in vec2 vSide;\nflat in vec2 vShape;\nflat in float vClump;\nuniform float uNearEnd;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin vec2 vUv;\nin float vPart;\nin float vHeightFrac;\nin float vSeed;\nin float vKind;\nin vec3 vLodFar;\n\
         out vec4 fragColor;\n\
         {LEAF_SHADOW_GLSL}\n{ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{surface}\n{TREE_LIGHT_GLSL}\n{}",
        r#"
void main() {
  // Complementary screen-space IGN dithered LOD crossfade (ZERO tree height shrinking or sprouting!)
  vec2 px = gl_FragCoord.xy;
  if (min(vLodFar.x, min(vLodFar.y, vLodFar.z)) < 0.995) {
    float dither = fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
    if (dither < 1.0 - vLodFar.x || dither >= vLodFar.y || dither >= vLodFar.z) discard;
  }

  vec3 sunDir = uSunDirInt.xyz;
  vec3 up = uPlanetUpTime.xyz;
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  float dist = distance(uCamPosAlt.xyz, vWorld);

  vec3 face = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  float isLeaf, boughAo, leafVar;
  vec2 tilt = vec2(0.0);
  float heightFrac = vHeightFrac;
  vec3 N;
  if (uImpostor > 0.5) {
    // Half way between two sides, some pixels show the one and some the other
    vec2 grid = vec2(1.0 / 32.0, 1.0 / (8.0 * TREE_VARIANTS)), dx = dFdx(vUv) * grid, dy = dFdy(vUv) * grid;
    float col = fract(52.9829189 * fract(dot(px + 23.0, vec2(0.00583715, 0.06711056)))) < vSide.y ? vSide.x : vAtlas.x;
    vec2 a = (vec2(col, vAtlas.y) + vUv) * grid, b = (vec2(col, vAtlas.z) + vUv) * grid;
    vec4 surf = mix(textureGrad(uTreeSurf, a, dx, dy), textureGrad(uTreeSurf, b, dx, dy), vAtlas.w);
    if (surf.a < 0.36) discard;
    vec4 nh = mix(textureGrad(uTreeNorm, a, dx, dy), textureGrad(uTreeNorm, b, dx, dy), vAtlas.w) / surf.a;
    surf.xyz /= surf.a;
    leafVar = surf.x;
    boughAo = surf.y;
    isLeaf = surf.z;
    heightFrac = nh.w;
    vec3 n = nh.xyz * 2.0 - 1.0;
    N = normalize(vNormal * n.x + cross(vToward, vNormal) * n.y + vToward * n.z);
  } else {
    treeCard(vUv, vPart, vClump, vHeightFrac, vSeed, vShape.x, isLeaf, boughAo, leafVar, tilt);
    N = treeNormal(vNormal, V, up, vUv, isLeaf, leafVar, tilt);
  }

  vec3 bark = treeBark(vUv, vSeed, vKind, heightFrac, vShape.x, leafVar);

  vec3 leaf = treeLeaf(vSeed, vKind, vShape.y);
  leaf *= (GROWN ? 0.36 + 1.18 * leafVar : 0.68 + 0.62 * leafVar) * mix(0.78, 1.20, heightFrac);
  if (uImpostor > 0.5) leaf *= 1.0 + 0.11 * vKind; // averaged needles lose their brightest glints
  // Close by, every leaf has a face in the light or lets it through, and a paler underside
  float through = 0.12, facing = 1.0;
  if (GROWN && uImpostor < 0.5 && isLeaf > 0.5) {
    float w = 1.0 - smoothstep(50.0, 190.0, dist);
    vec3 F = face;
    if (abs(dot(F, V)) < 0.22 * w * fract(52.9829189 * fract(dot(gl_FragCoord.xy + 9.0, vec2(0.06711056, 0.00583715))))) discard;
    if (dot(F, V) < 0.0) F = -F;
    F = normalize(F + vec3(tilt.x, tilt.y, -tilt.x) * 0.65);
    float s = dot(F, sunDir);
    through = mix(0.12, max(-s, 0.0), w);
    facing = mix(1.0, 0.42 + 1.25 * max(s, 0.0), w);
    leaf = mix(leaf, mix(vec3(dot(leaf, vec3(0.3, 0.6, 0.1))), leaf, 0.72) * 1.12, smoothstep(0.05, -0.45, dot(F, up)) * w);
  }
  vec3 albedo = mix(bark, leaf, isLeaf);

  // Vertex-lit atmosphere & cloud shadows + near cascaded shadows + PROSPECT backlit SSS + crownBounce!
  // Self-shadowing: from the shadow map nearby, estimated from facing and height where its texels outgrow the crowns
  float sunVis = mix(GROWN ? 0.20 : 0.32, 1.0, smoothstep(-0.30, 0.85, dot(N, sunDir) * 0.60 + (heightFrac - 0.35) * 0.70 + 0.30 * vKind));
  if (uImpostor < 0.5 && dist < uNearEnd * 1.05) {
    sunVis = mix(mix(GROWN ? 0.14 : 0.32, 1.0, leafShadow(vWorld, up, sunDir)), sunVis, smoothstep(uNearEnd * 0.70, uNearEnd * 1.05, dist));
  }
  vec3 col = treeLight(albedo, N, V, up, sunDir, isLeaf, vKind, vShape.y, heightFrac, boughAo, facing, through, sunVis, vSunLit, vAmbSky);
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

/// The nearest splats that the passes of web/gpu/forest.wgsl found, lit as trees are.
pub fn splat_light_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n\
         out vec3 vSunLit;\nout vec3 vAmbSky;\n\
         #define NO_CLOUDS\n{ATMO_COMMON_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  // All of them stand close enough for one light
  float rKm = ATMO_RE + max(uCamPosAlt.w, 0.01), sunH = dot(uPlanetUpTime.xyz, uSunDirInt.xyz);
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  vSunLit = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  vAmbSky = max(skyMs * 0.46, vec3(0.002, 0.004, 0.008)) * (0.08 + 0.92 * dayAmt) + nightLight(uPlanetUpTime.xyz, dayAmt);
  gl_Position = vec4(p, 0.5, 1.0);
}
"#
    )
}

/// Light on rocks of the Moon, as its ground takes it: no air, so nothing but the sun and what the dust throws back.
const MOON_ROCK_GLSL: &str = r#"
uniform vec3 uMoonUp; // zero on the Earth
vec3 moonRock(vec3 a, float open, vec3 N, vec3 V, vec3 L, float vis) {
  float high = dot(uMoonUp, L), nl = dot(N, L), day = smoothstep(-0.02, 0.06, high);
  float ndl = max(nl, 0.0) * day, ndv = max(dot(N, V), 0.08);
  float ls = ndl / max(ndl + ndv, 0.10) * 1.42;
  float diff = mix(ndl, ls, 0.36) * vis;
  float down = 0.5 - 0.5 * dot(N, uMoonUp);
  float back = max(high, 0.0) * (0.035 + 0.10 * down) * (0.3 + 0.7 * open);
  float opp = pow(max(dot(V, L), 0.0), 10.0) * 0.26 * ndl * vis;
  return a * (0.004 + (diff + back + opp) * 1.32) + vec3(0.002, 0.003, 0.006) * open;
}
"#;

pub fn splat_light_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         uniform sampler2D uSplatSurface;\nuniform sampler2D uSplatFaces;\nuniform sampler2D uSplatMore;\nuniform highp sampler2D uSplatNear;\n\
         uniform vec4 uLens; // middle of the picture, 1 / focal length in pixels\n\
         uniform float uNearEnd;\n\
         in vec3 vSunLit;\nin vec3 vAmbSky;\nout vec4 fragColor;\n\
         {LEAF_SHADOW_GLSL}\n{ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{TREE_SURFACE_GLSL}\n{TREE_LIGHT_GLSL}\n{DEEP_GLSL}\n{MOON_ROCK_GLSL}\n{}",
        r#"
vec3 unfold(vec2 e) {
  vec2 q = e * 2.0 - 1.0;
  vec3 n = vec3(q, 1.0 - abs(q.x) - abs(q.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  return normalize(n);
}

// Undergrowth takes the light as the tufts of `grass_fs` do
vec3 lowLight(float shade, float open, float sort, float hue, float moist, float h, vec3 F, vec3 V, vec3 up, vec3 sunDir, float dist, vec3 E0) {
  vec3 a;
  float petal = 0.0;
  if (sort > 2.5) {
    vec3 low = mix(vec3(0.165, 0.180, 0.066), vec3(0.090, 0.180, 0.044), moist), high = mix(vec3(0.385, 0.375, 0.142), vec3(0.265, 0.395, 0.098), moist);
    if (hue > 4.5) {
      low = hue < 5.5 ? vec3(0.285, 0.235, 0.105) : hue < 6.5 ? vec3(0.150, 0.045, 0.050) : mix(vec3(0.185, 0.140, 0.060), vec3(0.140, 0.140, 0.055), moist);
      high = hue < 5.5 ? mix(vec3(0.590, 0.490, 0.255), vec3(0.500, 0.450, 0.205), moist) : hue < 6.5 ? vec3(0.330, 0.085, 0.085) : mix(vec3(0.375, 0.275, 0.115), vec3(0.300, 0.290, 0.110), moist);
    }
    a = mix(low, high, smoothstep(0.0, 0.8, h)) * (0.62 + 0.70 * shade);
    // Dry country is paler from afar
    if (hue > 4.5 && hue != 6.0) a = mix(a, (hue < 5.5 ? vec3(0.490, 0.430, 0.185) : vec3(0.360, 0.325, 0.155)) * (0.8 + 0.4 * shade), 0.7 * smoothstep(10.0, 60.0, dist));
  } else if (shade > 0.505) {
    petal = 1.0;
    a = hue < 1.0 ? vec3(0.90, 0.88, 0.84) : hue < 2.0 ? vec3(0.88, 0.62, 0.05) : hue < 3.0 ? vec3(0.46, 0.27, 0.72) : hue < 4.0 ? vec3(0.80, 0.34, 0.46) : hue < 5.0 ? vec3(0.22, 0.33, 0.80) : vec3(0.74, 0.10, 0.05);
    a = shade < 0.56 ? vec3(0.80, 0.52, 0.06) : a * (0.55 + 0.45 * shade);
  } else {
    float v = shade * 2.0;
    // Autumn leaves, brown ones, straw, petals, needles
    vec3 one = hue < 0.5 ? vec3(0.20, 0.115, 0.055) : hue < 1.5 ? vec3(0.110, 0.085, 0.050) : hue < 2.5 ? vec3(0.32, 0.26, 0.13) : hue < 3.5 ? vec3(0.72, 0.50, 0.53) : hue < 4.5 ? vec3(0.095, 0.070, 0.042) : vec3(0.24, 0.19, 0.10);
    vec3 two = hue < 0.5 ? vec3(0.36, 0.20, 0.07) : hue < 1.5 ? vec3(0.190, 0.140, 0.078) : hue < 2.5 ? vec3(0.46, 0.39, 0.21) : hue < 3.5 ? vec3(0.86, 0.72, 0.72) : hue < 4.5 ? vec3(0.170, 0.115, 0.060) : vec3(0.36, 0.29, 0.15);
    a = mix(mix(one, two, v), one * 0.68, smoothstep(0.6, 0.9, fract(v * 7.3)));
  }
  float sunH = dot(up, sunDir);
  float above = 1.25 * (1.0 - h);
  float hotspot = 1.0 - exp(-acos(clamp(dot(sunDir, V), -1.0, 1.0)) / 0.12);
  float sunGap = mix(exp(-0.30 * above / max(sunH, 0.14) * hotspot), 1.0, petal * 0.8);
  float skyGap = mix(exp(-0.62 * above) * mix(0.55, 1.0, open), 1.0, petal * 0.8);
  vec3 N = normalize(mix(F, up, 0.25 + 0.55 * smoothstep(8.0, 40.0, dist)));
  float ndl = dot(N, sunDir);
  float leafy = sort > 2.5 ? 1.0 : 0.35 + 0.4 * petal;
  vec3 aT = a * mix(kLeafTransmission, vec3(0.70), petal);
  float backGlow = pow(max(dot(-sunDir, V), 0.0), 4.0);
  vec3 trans = aT * (max(-ndl, 0.0) * 0.55 + (0.28 + 0.52 * backGlow) * smoothstep(-0.04, 0.16, sunH)) * 0.62 * leafy;
  vec3 bounce = E0 * max(sunH, 0.0) * (1.0 - sunGap) * 0.45 * (a + aT);
  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(F, H), 0.0), 26.0) * 0.16 * max(ndl, 0.0) * (1.0 - smoothstep(10.0, 32.0, dist)) * step(2.5, sort);
  return E0 * sunGap * (a * max(ndl, 0.0) + trans + spec) + a * (vAmbSky * multiBounceAO(skyGap, a) + bounce);
}

// Stone, wood, corals and sea plants (`splat_things.rs`): what a splat is made of tells how it takes the light.
// `of`: 0 stone, 1 stone of the shore, 2 coral, 3 wood, 4 moist flesh, 5 turf; `way`: 0 stiff, 1 soft, 2 glows, 3 a thin leaf
vec3 thingLight(vec3 a, float open, float of, float way, vec3 N, vec3 V, vec3 world, vec3 up, vec3 sunDir, vec3 E0, vec3 sky) {
  if (dot(uMoonUp, uMoonUp) > 0.5) {
    float s = sampleSunShadow(world, N, sunDir) * mix(smoothstep(0.0, 0.30, open + 0.3 * max(dot(N, sunDir), 0.0)), 1.0, 0.3);
    float d = distance(uCamPosAlt.xyz, world), w = 1.0 - smoothstep(12.0, 45.0, d);
    if (w > 0.0) {
      vec4 g = pNoise3Grad((world + uOriginModMobile.xyz) * 8.0, 32768.0), h = pNoise3Grad((world + uOriginModMobile.xyz) * 26.0, 106496.0);
      N = normalize(N - w * (0.42 * g.yzw + 0.30 * h.yzw * (1.0 - smoothstep(4.0, 14.0, d))));
      a *= 1.0 + w * (0.34 * (g.x - 0.5) - 0.5 * smoothstep(0.32, 0.12, h.x));
    }
    return moonRock(a, open, N, V, sunDir, s);
  }
  float sunH = dot(up, sunDir), wet = 0.0;
  if (of == 1.0) {
    // Between the tides: weed below, a pale belt of barnacles, then dark lichen
    float y = uCamPosAlt.w * 1000.0 + dot(world - uCamPosAlt.xyz, up);
    y += 0.5 * (pNoise3Grad((world + uOriginModMobile.xyz) * 0.5, 4096.0).x - 0.5);
    a = mix(a, vec3(dot(a, vec3(0.4, 0.45, 0.15))) * vec3(1.08, 1.0, 0.90), smoothstep(0.1, 0.9, y));
    a = mix(a, a * vec3(0.42, 0.41, 0.39), smoothstep(3.6, 2.4, y) * 0.75);
    a = mix(a, vec3(0.34, 0.32, 0.27) * (0.5 + open), 0.65 * smoothstep(0.35, 0.65, y) * smoothstep(1.5, 1.0, y));
    a = mix(a, mix(vec3(0.075, 0.080, 0.022), vec3(0.150, 0.120, 0.035), open), 0.80 * smoothstep(0.60, 0.25, y) * smoothstep(-9.0, -1.0, y));
    wet = smoothstep(1.3, 0.2, y);
  }
  float ndl = dot(N, sunDir);
  float soft = of == 4.0 ? 0.22 : of == 5.0 ? 0.15 : of == 2.0 ? 0.10 : 0.0;
  float lit = max((ndl + soft) / (1.0 + soft), 0.0);
  float vis = sunH > -0.05 ? sunShadowMaps(world, N, sunDir) * leafShade(world + N * 0.06, 0.22) : 0.0;
  // Light finds no way into the hollows
  vis *= mix(smoothstep(0.0, 0.45, open + 0.35 * max(ndl, 0.0)), 1.0, 0.35);
  float upward = 0.60 + 0.40 * dot(N, up);
  vec3 col = a * (E0 * lit * vis + sky * upward * multiBounceAO(open, a));
  // Off the ground, or the floor of the sea
  col += a * E0 * max(sunH, 0.0) * 0.11 * open * (1.0 - upward);
  if (way == 3.0) {
    float back = pow(max(dot(-sunDir, V), 0.0), 3.0);
    col += a * vec3(1.15, 1.10, 0.55) * E0 * vis * (max(-ndl, 0.0) * 0.55 + 0.35 * back + 0.10) * open;
  }
  float shine = way == 3.0 ? 0.05 : of == 4.0 ? 0.30 : of == 1.0 ? 0.35 * wet : 0.05;
  vec3 H = normalize(sunDir + V);
  col += E0 * vis * shine * pow(max(dot(N, H), 0.0), of == 4.0 ? 60.0 : 24.0) * step(0.0, ndl);
  if (uFlags.z > 0.01) {
    float down = uFlags.z - dot(world - uCamPosAlt.xyz, up);
    col += a * E0 * caustics(world + uOriginModMobile.xyz, uPlanetUpTime.w) * max(dot(N, up) * 0.8 + 0.2, 0.0) * exp(-max(down, 0.0) / 16.0) * 1.1 * open;
    col += a * diverLamp(world, N) * (0.35 + 0.65 * open);
  }
  else {
    float down = -(uCamPosAlt.w * 1000.0 + dot(world - uCamPosAlt.xyz, up));
    if (down > 0.0) col = (col + a * E0 * vis * shallowNet(world + uOriginModMobile.xyz, uPlanetUpTime.w, down) * max(dot(N, up) * 0.8 + 0.2, 0.0)) * seaThrough(down);
  }
  if (way == 2.0) col += a * 1.5 * (0.85 + 0.25 * sin(uPlanetUpTime.w * 1.3 + world.x * 3.0));
  return col;
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  float near = texelFetch(uSplatNear, px, 0).r;
  if (near == 0.0) discard;
  bool thing = near < 0.0;
  near = abs(near);
  vec4 surf = texelFetch(uSplatSurface, px, 0), faces = texelFetch(uSplatFaces, px, 0), more = texelFetch(uSplatMore, px, 0);
  float code = floor(surf.z * 255.0 + 0.5);
  float sort = floor(code / 64.0), tint = mod(floor(code / 8.0), 8.0), shape = mod(code, 8.0);
  // The wood of trees has no tint, but more shapes
  if (sort == 0.0) shape = mod(code, 16.0);
  float isLeaf = sort == 1.0 ? 1.0 : 0.0, conifer = shape == 1.0 ? 1.0 : 0.0, seed = surf.w, h = more.x;

  vec3 up = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz;
  vec2 q = (gl_FragCoord.xy - uLens.xy) * uLens.z;
  vec3 ray = uCamFwdFov.xyz + uCamRightAspect.xyz * q.x + uCamUpPad.xyz * q.y;
  vec3 world = uCamPosAlt.xyz + ray / near;
  vec3 V = -normalize(ray);
  float dist = length(ray) / near;
  vec3 F = unfold(faces.xy), N = unfold(faces.zw);

  float through = 0.12, facing = 1.0;
  vec3 albedo;
  if (thing) sort = 2.0;
  if (sort == 0.0) {
    float bark = barkLayer(shape, seed);
    vec4 s = textureLod(uLeaves, vec3(more.zw, bark), max(log2(dist * uLens.z * 290.0), 0.0));
    albedo = treeBark(vec2(0.0), seed, conifer, h, shape, s.x);
    N = treeNormal(F, V, up, more.zw, 0.0, s.x, s.yz * 2.0 - 1.0);
  }
  if (isLeaf > 0.5 && !thing) {
    vec3 leaf = treeLeaf(seed, conifer, tint) * (0.36 + 1.18 * surf.x) * mix(0.78, 1.20, h);
    // Close by, every leaf has a face in the light or lets it through; far away one splat stands for a sprig
    float w = (1.0 - smoothstep(0.02, 0.45, more.y)) * (1.0 - 0.6 * smoothstep(50.0, 190.0, dist));
    float s = dot(F, sunDir);
    through = mix(0.12, max(-s, 0.0), w);
    facing = mix(1.0, 0.42 + 1.25 * max(s, 0.0), w);
    leaf = mix(leaf, mix(vec3(dot(leaf, vec3(0.3, 0.6, 0.1))), leaf, 0.72) * 1.12, smoothstep(0.05, -0.45, dot(F, up)) * w);
    albedo = leaf;
  }

  float sunVis = mix(0.20, 1.0, smoothstep(-0.30, 0.85, dot(N, sunDir) * 0.60 + (h - 0.35) * 0.70 + 0.30 * conifer));
  if (dist < uNearEnd * 1.05 && !thing) {
    sunVis = mix(mix(0.14, 1.0, leafShadow(world, up, sunDir)), sunVis, smoothstep(uNearEnd * 0.70, uNearEnd * 1.05, dist));
  }
  vec3 roKm = up * (ATMO_RE + max(uCamPosAlt.w, 0.01)) + (world - uCamPosAlt.xyz) * 0.001;
  vec3 sunLit = vSunLit * evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, uCamPosAlt.w);
  float made = floor(faces.z * 255.0 + 0.5);
  vec3 dim = seaDim(world);
  vec3 col = thing ? thingLight(surf.rgb * surf.rgb, surf.a, mod(made, 16.0), floor(made / 16.0), F, V, world, up, sunDir, sunLit * dim, vAmbSky * dim)
           : sort >= 2.0 ? lowLight(surf.x, surf.y, sort, shape, tint / 7.0, h, F, V, up, sunDir, dist, sunLit * sampleSunShadow(world, up, sunDir))
                         : treeLight(albedo, N, V, up, sunDir, isLeaf, conifer, tint, h, surf.y, facing, through, sunVis, sunLit, vAmbSky);
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
  // Reversed depth, as the projection makes it
  float n = uProjParams.x, f = uProjParams.y;
  gl_FragDepth = clamp((f * near - 1.0) * n / (f - n), 0.0, 1.0);
}
"#
    )
}

/// Regional PBR Architectural & Interior Fragment Shader:
/// - ZERO wall flickering (face-tangent UV eliminates integer-plane hash Z-fighting!)
/// - 6 Geographic Regional Architectural Styles + 4 Urban Zones
/// - Procedural PBR brick/stone/concrete/timber courses, window mullions, marble/oak interior floors & ceiling lights (`matId 0..11`)!
pub fn building_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         uniform float uFarMode;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vLocal;\nin vec3 vLocalNorm;\nin vec2 vMatAo;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vSeed;\nin float vStyleZone;\nin vec2 vLodFar;\nflat in vec2 vBay;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{}\n{}\n{MATERIAL_GLSL}\n{ROOM_LIGHT_GLSL}\n{}",
        town_shaders::either(town_shaders::PATTERN_GLSL, ""),
        town_shaders::either(town_shaders::ROOM_GLSL, ""),
        r#"
float bHash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float bVal2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(bHash(i), bHash(i + vec2(1.0, 0.0)), u.x),
    mix(bHash(i + vec2(0.0, 1.0)), bHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

// Cyberpunk facade dressing shared by the voxel, hero and skyline tiers. `uv` is metres on the wall.
int gCulture = 0;

// Eight cultures (see `regional.rs`): Eastern, Desert, Stepped, Northern, Southern, Western, Savanna, Oceanic
const vec3 CUL_WALL_A[8] = vec3[8](vec3(0.80, 0.77, 0.71), vec3(0.80, 0.67, 0.48), vec3(0.62, 0.56, 0.46), vec3(0.60, 0.20, 0.15),
                                   vec3(0.78, 0.50, 0.34), vec3(0.58, 0.31, 0.23), vec3(0.62, 0.38, 0.23), vec3(0.82, 0.79, 0.72));
const vec3 CUL_WALL_B[8] = vec3[8](vec3(0.56, 0.24, 0.17), vec3(0.88, 0.82, 0.72), vec3(0.72, 0.36, 0.24), vec3(0.72, 0.66, 0.48),
                                   vec3(0.84, 0.74, 0.52), vec3(0.70, 0.66, 0.58), vec3(0.76, 0.56, 0.36), vec3(0.50, 0.34, 0.22));
const vec3 CUL_ACC[8]    = vec3[8](vec3(0.24, 0.12, 0.09), vec3(0.90, 0.86, 0.76), vec3(0.46, 0.41, 0.34), vec3(0.84, 0.83, 0.79),
                                   vec3(0.58, 0.27, 0.18), vec3(0.72, 0.69, 0.62), vec3(0.32, 0.20, 0.12), vec3(0.34, 0.23, 0.15));
const vec3 CUL_ROOF_A[8] = vec3[8](vec3(0.17, 0.21, 0.27), vec3(0.10, 0.42, 0.52), vec3(0.50, 0.45, 0.37), vec3(0.15, 0.20, 0.24),
                                   vec3(0.66, 0.44, 0.24), vec3(0.24, 0.28, 0.33), vec3(0.50, 0.40, 0.22), vec3(0.46, 0.36, 0.22));
const vec3 CUL_ROOF_B[8] = vec3[8](vec3(0.15, 0.31, 0.25), vec3(0.72, 0.52, 0.16), vec3(0.56, 0.25, 0.17), vec3(0.16, 0.40, 0.32),
                                   vec3(0.74, 0.60, 0.26), vec3(0.24, 0.42, 0.36), vec3(0.40, 0.29, 0.16), vec3(0.74, 0.75, 0.72));
const vec3 CUL_TRIM[8]   = vec3[8](vec3(0.68, 0.16, 0.10), vec3(0.08, 0.36, 0.62), vec3(0.16, 0.50, 0.44), vec3(0.72, 0.56, 0.16),
                                   vec3(0.20, 0.50, 0.56), vec3(0.20, 0.36, 0.28), vec3(0.78, 0.42, 0.12), vec3(0.72, 0.24, 0.14));
// Main, second and accent colour of the lights of a neon city
const vec3 CUL_NEON[24] = vec3[24](
  vec3(1.0, 0.06, 0.36), vec3(1.0, 0.30, 0.06), vec3(0.04, 0.74, 1.0),
  vec3(1.0, 0.52, 0.10), vec3(0.06, 0.86, 0.82), vec3(0.20, 0.30, 1.0),
  vec3(0.10, 1.0, 0.50), vec3(1.0, 0.40, 0.06), vec3(1.0, 0.10, 0.22),
  vec3(0.16, 0.56, 1.0), vec3(0.52, 0.30, 1.0), vec3(0.80, 0.94, 1.0),
  vec3(1.0, 0.36, 0.04), vec3(1.0, 0.06, 0.56), vec3(1.0, 0.80, 0.20),
  vec3(1.0, 0.06, 0.48), vec3(0.04, 0.74, 1.0), vec3(0.46, 0.16, 1.0),
  vec3(1.0, 0.24, 0.05), vec3(1.0, 0.70, 0.12), vec3(0.20, 0.90, 0.36),
  vec3(0.06, 0.92, 0.76), vec3(0.10, 0.50, 1.0), vec3(0.92, 0.20, 0.80));

vec3 neonHue(float h) {
  return CUL_NEON[gCulture * 3 + ((h < 0.46) ? 0 : ((h < 0.84) ? 1 : 2))];
}

vec3 cyberFacade(vec2 uv, float seed, float pxM, bool windows, bool far, inout vec3 albedo, inout float glass) {
  vec3 e = vec3(0.0);
  float s3 = fract(seed * 57.31 + 0.37);
  float s4 = fract(seed * 91.17 + 0.71);
  if (windows) {
    // Ribbon windows: whole floors share a lighting mood, individual bays switch off
    vec2 sc = vec2(1.0 / mix(1.6, 3.4, s3), 1.0 / 3.3);
    vec2 g = uv * sc;
    vec2 id = floor(g);
    vec2 f = fract(g);
    float w = 1.0 - smoothstep(0.35, 1.1, pxM * sc.x);
    float pane = smoothstep(0.05, 0.12, f.x) * smoothstep(0.05, 0.12, 1.0 - f.x) * smoothstep(0.22, 0.30, f.y) * smoothstep(0.10, 0.18, 1.0 - f.y);
    float floorOn = bHash(vec2(id.y, seed * 71.0));
    float bay = bHash(id + vec2(seed * 41.0, 7.0));
    // Most towers are near-black silhouettes; only some floors are busy
    float on = step(mix(0.42, 1.02, floorOn * mix(0.75, 1.0, s3)), bay);
    vec3 tint = (s4 < 0.42) ? vec3(1.0, 0.66, 0.26) : ((s4 < 0.80) ? vec3(0.42, 0.80, 1.0) : vec3(1.0, 0.36, 0.74));
    tint = mix(tint, vec3(1.0, 0.90, 0.72), step(0.72, bHash(id + 3.3)) * 0.7);
    // When bays are sub-pixel, keep the floor-by-floor rhythm; only fade that out once floors merge too
    float wF = 1.0 - smoothstep(0.35, 1.1, pxM * sc.y);
    float floorAvg = mix(0.13, 0.42 * clamp((1.0 - floorOn * mix(0.75, 1.0, s3)) * 1.4 - 0.12, 0.0, 1.0), wF);
    float cover = mix(floorAvg, pane * on, w);
    e += tint * cover * mix(0.55, 1.35, bay);
    glass = mix(0.35, pane, w);
    albedo = mix(albedo, vec3(0.045, 0.065, 0.095), glass * 0.85);
  }
  // Vertical light bars running up part of the shaft
  float lane = floor(uv.x / 5.5);
  float lh = bHash(vec2(lane, seed * 133.0));
  if (lh > 0.80) {
    float x = abs(fract(uv.x / 5.5) - 0.5) * 5.5;
    float hw = max(0.13, pxM * 0.7);
    float y0 = 8.0 + 34.0 * fract(lh * 37.0);
    float seg = step(y0, uv.y) * step(uv.y, y0 + 18.0 + 90.0 * fract(lh * 91.0));
    e += neonHue(fract(lh * 217.0)) * (1.0 - smoothstep(hw * 0.7, hw * 1.3, x)) * seg * (0.26 / (hw + 0.13)) * 3.4;
  }
  // Diamond lattice on landmark towers
  if (s4 > 0.86 && uv.y > 16.0) {
    vec2 q = vec2(uv.x / 9.0, uv.y / 15.0);
    float d = min(abs(fract(q.x + q.y) - 0.5), abs(fract(q.x - q.y) - 0.5)) * 7.7;
    float hw = max(0.12, pxM * 0.7);
    e += neonHue(s3) * (1.0 - smoothstep(hw * 0.7, hw * 1.3, d)) * (0.24 / (hw + 0.12)) * 2.4;
  }
  // Setback ring lights
  float ring = abs(fract(uv.y / 27.0 + s3) - 0.5) * 27.0;
  float rhw = max(0.10, pxM * 0.7);
  e += neonHue(s4) * (1.0 - smoothstep(rhw * 0.7, rhw * 1.3, ring)) * (0.20 / (rhw + 0.10)) * step(0.45, s3) * 1.6;
  if (far) {
    // Skyline stand-ins for the billboards and blade signs that only exist as geometry nearby
    vec2 bc = floor(uv / vec2(8.0, 17.0));
    vec2 bf = fract(uv / vec2(8.0, 17.0));
    float bh = bHash(bc + vec2(seed * 211.0, 1.7));
    float slim = step(0.5, fract(bh * 29.0));
    float bx = step(mix(0.10, 0.40, slim), bf.x) * step(bf.x, mix(0.90, 0.60, slim)) * step(0.12, bf.y) * step(bf.y, 0.88);
    float isB = step(0.90, bh) * bx * step(9.0, uv.y);
    e = mix(e, neonHue(fract(bh * 71.0)) * 1.9, isB);
  }
  return e;
}

void main() {
  // Complementary screen-space IGN dithered 3-tier Building LOD:
  // uFarMode == 0.0 (Tier-1 Voxel): keeps [0, lodAlpha) -> complements BOTH Tier-0 Hero & Tier-2 Far Skyline!
  // uFarMode < -0.5 (Tier-0 Hero) OR uFarMode > 0.5 (Tier-2 Far): keeps [1.0 - lodAlpha, 1.0) -> ZERO overlap/holes!
  float lodAlpha = vLodFar.x;
  float farAlpha = vLodFar.y;
  if (lodAlpha < 0.995 || farAlpha < 0.995) {
    float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    if (abs(uFarMode) < 0.5) {
      if (lodAlpha < 0.995 && dither >= lodAlpha) discard;
    } else {
      if (lodAlpha < 0.995 && dither < (1.0 - lodAlpha)) discard;
      if (farAlpha < 0.995 && dither >= farAlpha) discard;
    }
  }

  vec3 N = normalize(vNormal);
  vec3 toCam = uCamPosAlt.xyz - vWorld;
  float camDist = length(toCam);
  vec3 V = toCam / max(camDist, 1e-4);
  vec3 sunDir = uSunDirInt.xyz;
  vec3 up = uPlanetUpTime.xyz;
  float sunH = dot(up, sunDir);

  int matId = int(floor(vMatAo.x + 0.5));
  float voxelAo = clamp(vMatAo.y, 0.35, 1.0);
  int style = int(floor(mod(vStyleZone + 0.5, 8.0)));
  int zone  = int(mod(floor((vStyleZone + 0.5) / 8.0), 4.0));
  int culture = clamp(int(floor((vStyleZone + 0.5) / 32.0)), 0, 7);
  gCulture = culture;
  float s2 = fract(vSeed * 13.71 + 0.19);

  // Face-tangent 2D coordinates (NEVER evaluates floor() along the face's normal axis -> 100% ZERO wall flicker!)
  vec3 ln = normalize(vLocalNorm);
  vec3 absLn = abs(ln);
  vec2 surfUv = (absLn.x > 0.55) ? vec2(vLocal.z, vLocal.y)
              : ((absLn.y > 0.55) ? vec2(vLocal.x, vLocal.z) : vec2(vLocal.x, vLocal.y));
  // Smooth distance-filtered micro-detail fade (crisp up close, 0 Moire shimmer at mid/far range!)
  float microFade = 1.0 - smoothstep(38.0, 195.0, camDist);
  float fineGrain = (microFade > 0.0) ? (bVal2(surfUv * 3.8 + vec2(vSeed * 17.0, float(style) * 5.0)) - 0.5) * 0.10 * microFade : 0.0;

  // Select authentic regional material palette (6 cultural/climate regions!)
  vec3 colFound = vec3(0.28, 0.27, 0.26);
  vec3 colWall  = vec3(0.54, 0.51, 0.47);
  vec3 colAcc   = vec3(0.34, 0.33, 0.32);
  vec3 colRoof  = vec3(0.26, 0.25, 0.26);
  vec3 colTrim  = vec3(0.46, 0.26, 0.18);
  vec3 colMetal = vec3(0.42, 0.45, 0.48);

  if (style == 0) {
    colFound = vec3(0.32, 0.31, 0.30);
    colWall  = mix(vec3(0.74, 0.71, 0.65), vec3(0.48, 0.33, 0.21), step(0.55, s2));
    colAcc   = vec3(0.22, 0.14, 0.09);
    colRoof  = mix(vec3(0.22, 0.24, 0.27), vec3(0.58, 0.62, 0.66), smoothstep(0.60, 0.95, s2));
    colTrim  = mix(vec3(0.52, 0.16, 0.14), vec3(0.16, 0.34, 0.20), step(0.5, vSeed));
  } else if (style == 1) {
    colFound = vec3(0.26, 0.27, 0.29);
    colWall  = (s2 < 0.42) ? vec3(0.54, 0.17, 0.14)
             : ((s2 < 0.74) ? vec3(0.68, 0.55, 0.26) : vec3(0.28, 0.38, 0.48));
    colAcc   = vec3(0.80, 0.80, 0.78);
    colRoof  = vec3(0.16, 0.18, 0.21);
    colTrim  = vec3(0.78, 0.78, 0.76);
  } else if (style == 2) {
    colFound = vec3(0.48, 0.39, 0.29);
    colWall  = mix(vec3(0.76, 0.62, 0.45), vec3(0.66, 0.46, 0.32), s2);
    colAcc   = vec3(0.56, 0.42, 0.28);
    colRoof  = vec3(0.62, 0.50, 0.36);
    colTrim  = mix(vec3(0.16, 0.48, 0.54), vec3(0.66, 0.30, 0.18), step(0.45, vSeed));
  } else if (style == 3) {
    colFound = vec3(0.30, 0.31, 0.32);
    colWall  = mix(vec3(0.78, 0.77, 0.73), vec3(0.66, 0.62, 0.55), s2 * 0.65);
    colAcc   = vec3(0.16, 0.13, 0.11);
    colRoof  = mix(vec3(0.18, 0.22, 0.27), vec3(0.25, 0.28, 0.32), vSeed);
    colTrim  = mix(vec3(0.64, 0.16, 0.12), vec3(0.14, 0.24, 0.44), step(0.48, s2));
  } else if (style == 4) {
    colFound = vec3(0.42, 0.39, 0.34);
    colWall  = mix(vec3(0.84, 0.79, 0.69), vec3(0.82, 0.68, 0.56), s2);
    colAcc   = vec3(0.72, 0.66, 0.56);
    colRoof  = mix(vec3(0.64, 0.28, 0.16), vec3(0.54, 0.22, 0.13), vSeed);
    colTrim  = mix(vec3(0.16, 0.44, 0.64), vec3(0.24, 0.46, 0.28), step(0.5, s2));
  } else if (style == 6) {
    // Cyber-neon: wet graphite, navy composite and oxidised panels
    colFound = vec3(0.075, 0.080, 0.092);
    colWall  = (s2 < 0.55) ? vec3(0.085, 0.100, 0.135) : ((s2 < 0.82) ? vec3(0.120, 0.120, 0.132) : vec3(0.150, 0.098, 0.090));
    colAcc   = vec3(0.060, 0.068, 0.088);
    colRoof  = vec3(0.070, 0.075, 0.086);
    colTrim  = mix(vec3(0.16, 0.10, 0.20), vec3(0.08, 0.17, 0.21), step(0.5, vSeed));
    colMetal = vec3(0.20, 0.22, 0.26);
  } else {
    colFound = vec3(0.27, 0.27, 0.28);
    colWall  = (s2 < 0.38) ? vec3(0.52, 0.26, 0.19)
             : ((s2 < 0.72) ? vec3(0.64, 0.60, 0.54) : vec3(0.46, 0.48, 0.50));
    colAcc   = vec3(0.32, 0.33, 0.35);
    colRoof  = mix(vec3(0.21, 0.22, 0.25), vec3(0.32, 0.22, 0.18), vSeed);
    colTrim  = mix(vec3(0.18, 0.36, 0.26), vec3(0.56, 0.20, 0.16), step(0.5, vSeed));
  }

  if (zone != 3) {
    vec3 cw = mix(CUL_WALL_A[culture], CUL_WALL_B[culture], step(0.55, fract(vSeed * 7.7 + 0.3)));
    vec3 cr = mix(CUL_ROOF_A[culture], CUL_ROOF_B[culture], step(0.55, fract(vSeed * 5.3 + 0.1)));
    if (style == 6) {
      // The stone, plaster or timber of the region shows by day; at night the lights take over
      colWall = mix(colWall, cw * mix(0.36, 0.72, s2), 0.82);
      colAcc  = mix(colAcc, CUL_ACC[culture] * 0.62, 0.80);
      // Flat roofs stay asphalt: the colour belongs to domes, eaves and spires
      colRoof = mix(colRoof, cr * 1.05, 0.94 * (1.0 - smoothstep(0.93, 0.99, ln.y)));
      colTrim = mix(colTrim, CUL_TRIM[culture] * 0.90, 0.80);
    } else {
      colWall = mix(colWall, cw * (0.92 + 0.16 * s2), 0.74);
      colAcc  = mix(colAcc, CUL_ACC[culture], 0.80);
      colRoof = mix(colRoof, cr, 0.80);
      colTrim = mix(colTrim, CUL_TRIM[culture], 0.70);
    }
  }
  if (style == 6) {
    // Megacity towers keep one palette across zones
  } else if (zone == 0) {
    colWall  = mix(colWall, mix(vec3(0.62, 0.64, 0.66), vec3(0.42, 0.45, 0.48), s2), 0.28);
    colAcc   = mix(colAcc, vec3(0.24, 0.26, 0.30), 0.35);
    colRoof  = mix(colRoof, vec3(0.24, 0.25, 0.28), 0.22);
  } else if (zone == 3) {
    colWall  = mix(vec3(0.42, 0.43, 0.44), vec3(0.48, 0.26, 0.20), step(0.62, s2));
    colAcc   = vec3(0.24, 0.26, 0.29);
    colRoof  = vec3(0.20, 0.23, 0.26);
    colTrim  = vec3(0.68, 0.36, 0.12);
    colMetal = mix(vec3(0.50, 0.52, 0.54), vec3(0.38, 0.40, 0.42), vSeed);
  }

  // Smooth continuous surface modulation (replaces unstable integer-plane floor(vLocal)!)
  float smoothVar = 0.94 + 0.12 * bVal2(surfUv * 0.45 + vec2(vSeed * 19.0, 3.1));

  vec3 albedo = colWall * smoothVar;
  vec3 emissive = vec3(0.0);
  float glassMask = 0.0;
  float metalMask = 0.0;
  float glossMask = 0.0;
  float indoorBounce = 0.0;

  if (matId == 0) {
    // Cut ashlar foundation plinth stonework with subtle mortar seams!
    vec2 stUv = surfUv * vec2(0.85, 1.55);
    float rowId = floor(stUv.y);
    vec2 stF = fract(vec2(stUv.x + mod(rowId, 2.0) * 0.5, stUv.y));
    float mortar = (smoothstep(0.04, 0.08, stF.x) * smoothstep(0.04, 0.08, 1.0 - stF.x)
                  * smoothstep(0.05, 0.10, stF.y) * smoothstep(0.05, 0.10, 1.0 - stF.y));
    float stoneTint = 0.92 + 0.16 * bHash(vec2(floor(stUv.x + mod(rowId, 2.0) * 0.5), rowId + vSeed * 13.0));
    albedo = colFound * mix(1.0, stoneTint * mix(0.74, 1.04, mortar), microFade) * (1.0 + fineGrain);
  } else if (matId == 1) {
    // High-definition regional facade texture (brick courses, precast panels, timber siding, or troweled stucco!)
    albedo = colWall * smoothVar * (1.0 + fineGrain);
    if (uFarMode > 0.5) {
      float fy = fract(vLocal.y * 0.25);
      float fx = fract((vLocal.x + vLocal.z) * 0.30);
      float winBand = step(0.24, fy) * step(fy, 0.78) * step(0.22, fx) * step(fx, 0.78);
      if (winBand > 0.5) {
        glassMask = 0.75;
        vec2 rId = floor(vec2(surfUv.x * 0.28, surfUv.y * 0.25));
        float roomRnd = bHash(rId + vec2(vSeed * 41.0, float(style) * 7.0));
        albedo = mix(vec3(0.08, 0.14, 0.22), vec3(0.16, 0.26, 0.36), 0.35 + 0.35 * roomRnd);
        float night = smoothstep(0.14, -0.06, sunH);
        emissive = vec3(1.0, 0.78, 0.44) * step(0.45, roomRnd) * (0.02 + 2.0 * night);
      }
    } else if (microFade > 0.01 && absLn.y < 0.55) {
      if (zone == 0 || (style == 5 && s2 >= 0.38)) {
        // Architectural stone/concrete facade cladding panels with crisp shadow joints!
        vec2 pUv = surfUv * vec2(0.55, 0.85);
        vec2 pF = fract(pUv);
        float seam = smoothstep(0.025, 0.055, pF.x) * smoothstep(0.025, 0.055, 1.0 - pF.x)
                   * smoothstep(0.030, 0.065, pF.y) * smoothstep(0.030, 0.065, 1.0 - pF.y);
        float panelTint = 0.94 + 0.12 * bHash(floor(pUv) + vec2(vSeed * 23.0, 5.7));
        albedo *= mix(1.0, panelTint * mix(0.78, 1.02, seam), microFade);
      } else if (style == 1 || (style == 0 && s2 >= 0.55)) {
        // Painted Nordic / Alpine vertical timber clapboard siding!
        float plankF = fract(surfUv.x * 2.8);
        float groove = smoothstep(0.05, 0.12, plankF) * smoothstep(0.05, 0.12, 1.0 - plankF);
        float plankVar = 0.93 + 0.14 * bHash(vec2(floor(surfUv.x * 2.8), vSeed * 19.0));
        albedo *= mix(1.0, plankVar * mix(0.76, 1.04, groove), microFade);
      } else if (style == 5 || zone == 3) {
        // Running-bond brickwork with warm mortar courses!
        vec2 bUv = surfUv * vec2(1.8, 3.8);
        float bRow = floor(bUv.y);
        vec2 bF = fract(vec2(bUv.x + mod(bRow, 2.0) * 0.5, bUv.y));
        float brick = smoothstep(0.05, 0.12, bF.x) * smoothstep(0.05, 0.12, 1.0 - bF.x)
                    * smoothstep(0.08, 0.16, bF.y) * smoothstep(0.08, 0.16, 1.0 - bF.y);
        float bTone = 0.88 + 0.24 * bHash(vec2(floor(bUv.x + mod(bRow, 2.0) * 0.5), bRow + vSeed * 29.0));
        vec3 mortarCol = vec3(0.56, 0.54, 0.50);
        albedo = mix(albedo, mix(mortarCol, albedo * bTone, brick), microFade * 0.85);
      } else {
        // Fine troweled Mediterranean / East Asian / Arid architectural plaster & stone courses!
        float courseLine = smoothstep(0.02, 0.06, fract(surfUv.y * 0.55));
        albedo *= mix(1.0, mix(0.86, 1.02, courseLine), microFade * 0.65);
      }
    }
  } else if (matId == 2) {
    // Structural pilasters, cornices & stone trim with subtle chamfer shading
    float trimBand = smoothstep(0.04, 0.10, fract(surfUv.y * 1.2));
    albedo = colAcc * smoothVar * mix(1.0, mix(0.86, 1.04, trimBand), microFade) * (1.0 + fineGrain);
  } else if (matId == 3) {
    // Flicker-free reflective architectural glass (Hero buildings already have real 3D mullions -> skip 2D grid!)
    vec2 winUv = surfUv * vec2(0.55, 0.32);
    vec2 wF = fract(winUv);
    float isHero = step(uFarMode, -0.5) * step(vMatAo.x, 3.1);
    float mullion = (1.0 - isHero) * (1.0 - (smoothstep(0.04, 0.08, wF.x) * smoothstep(0.04, 0.08, 1.0 - wF.x)
                         * smoothstep(0.05, 0.10, wF.y) * smoothstep(0.05, 0.10, 1.0 - wF.y)));
    mullion *= microFade;
    vec2 roomId = floor((surfUv - vec2(0.0, 0.35)) * vec2(0.28, 0.285));
    float roomRnd = bHash(roomId + vec2(vSeed * 41.0, float(style) * 13.0));
    float blindGrad = mix(0.76, 1.14, smoothstep(0.15, 0.85, wF.y));
    vec3 glassCol = mix(vec3(0.08, 0.14, 0.22), vec3(0.17, 0.27, 0.38), (zone == 0 ? 0.58 : 0.28) + 0.34 * roomRnd) * blindGrad;
    vec3 frameCol = colAcc * 0.65;
    albedo = mix(glassCol, frameCol, mullion);
    glassMask = 1.0 - mullion;
    float night = smoothstep(0.16, -0.06, sunH);
    float lit = step(zone == 0 ? 0.34 : 0.44, roomRnd) * (1.0 - mullion) * (1.0 - step(0.55, absLn.y));
    vec3 warmLamp = (style == 3 || style == 0)
      ? vec3(1.0, 0.74, 0.36)
      : mix(vec3(1.0, 0.80, 0.46), vec3(0.80, 0.90, 1.0), step(0.78, roomRnd));
    emissive = warmLamp * lit * (0.04 + 2.6 * night);
  } else if (matId == 4) {
    float tileCourse = 0.90 + 0.18 * sin(surfUv.y * 4.2 + surfUv.x * 0.4);
    albedo = colRoof * mix(1.0, tileCourse, microFade) * smoothVar;
  } else if (matId == 5) {
    // Storefront awnings & architectural trim with subtle woven awning stripes!
    float stripe = 0.90 + 0.16 * step(0.5, fract(surfUv.x * 1.4));
    albedo = colTrim * mix(1.0, stripe, microFade * 0.65) * smoothVar;
  } else if (matId == 6) {
    albedo = colMetal * smoothVar * (1.0 + fineGrain);
    metalMask = 0.68;
  } else if (matId == 7) {
    // Hero Interior: Warm matte plaster walls with 1.05m wood/stone wainscoting dado along bottom!
    float wainscot = 1.0 - smoothstep(0.95, 1.08, vLocal.y);
    vec3 wallInt = mix(vec3(0.84, 0.81, 0.75), vec3(0.76, 0.78, 0.80), float(zone == 0) * 0.65);
    // Every tenant has painted or papered to their own taste
    float wp = fract(vSeed * 23.17 + 0.11);
    vec3 paint = wp < 0.22 ? vec3(0.84, 0.81, 0.75) : wp < 0.36 ? vec3(0.58, 0.68, 0.64) : wp < 0.50 ? vec3(0.78, 0.62, 0.48)
               : wp < 0.62 ? vec3(0.44, 0.52, 0.62) : wp < 0.74 ? vec3(0.76, 0.70, 0.50) : wp < 0.86 ? vec3(0.66, 0.46, 0.42) : vec3(0.82, 0.84, 0.85);
    bool ceil7 = ln.y < -0.55;
    wallInt = ceil7 ? vec3(0.84, 0.83, 0.80) : mix(wallInt, paint, 0.80);
    if (!ceil7 && absLn.y < 0.55) {
      float kind = fract(vSeed * 51.3 + 0.4);
      if (kind < 0.25) wallInt *= 0.90 + 0.14 * step(0.5, fract(surfUv.x * 3.4));
      else if (kind < 0.42) {
        vec2 bq = surfUv * vec2(4.2, 12.5);
        bq.x += 0.5 * mod(floor(bq.y), 2.0);
        vec2 bf = fract(bq);
        // Painted over: bare red brick behind a window looks like a walled-up window
        wallInt = mix(wallInt * 0.80, wallInt * (0.94 + 0.10 * bHash(floor(bq))), step(0.05, bf.x) * step(0.10, bf.y) * microFade);
      } else if (kind < 0.54) wallInt = mix(wallInt * 0.72, vec3(0.44, 0.29, 0.17), 0.7) * (0.82 + 0.22 * bHash(vec2(floor(surfUv.x * 6.0), 4.0)));
    }
    vec3 dadoCol = mix((zone == 0) ? vec3(0.46, 0.44, 0.41) : vec3(0.42, 0.28, 0.17), paint * 0.45, step(0.5, fract(vSeed * 9.1)));
    albedo = mix(wallInt, dadoCol, wainscot * (1.0 - step(0.55, absLn.y))) * (1.0 + fineGrain * 0.5);
    indoorBounce = 1.0;
  } else if (matId == 8) {
    // Hero Interior: Polished architectural marble / terrazzo floor tiles (0.85m tile grid!)
    vec2 tUv = surfUv * 1.18;
    vec2 tF = fract(tUv);
    float grout = smoothstep(0.025, 0.055, tF.x) * smoothstep(0.025, 0.055, 1.0 - tF.x)
                * smoothstep(0.025, 0.055, tF.y) * smoothstep(0.025, 0.055, 1.0 - tF.y);
    float vein = bVal2(surfUv * 1.6 + vec2(vSeed * 9.0, 2.3));
    float checker = mod(floor(tUv.x) + floor(tUv.y), 2.0);
    vec3 marble = mix(vec3(0.76, 0.74, 0.70), vec3(0.64, 0.63, 0.61), checker * 0.35 + vein * 0.25);
    albedo = mix(vec3(0.44, 0.43, 0.41), marble, grout);
    glossMask = 0.52 * grout;
/*STONE*/    indoorBounce = 1.0;
  } else if (matId == 9) {
    // Hero Interior: Warm oak hardwood floor planks, staircases, reception desks & timber doors!
    vec2 pUv = vec2(surfUv.x * 4.2, surfUv.y * 0.65);
    float pId = floor(pUv.x);
    vec2 pF = fract(vec2(pUv.x, pUv.y + bHash(vec2(pId, 3.1)) * 3.0));
    float seam = smoothstep(0.04, 0.10, pF.x) * smoothstep(0.04, 0.10, 1.0 - pF.x)
               * smoothstep(0.02, 0.05, pF.y) * smoothstep(0.02, 0.05, 1.0 - pF.y);
    float grain = 0.88 + 0.22 * bVal2(vec2(surfUv.x * 16.0, surfUv.y * 2.2));
    float plankTone = 0.86 + 0.26 * bHash(vec2(pId, floor(pUv.y + bHash(vec2(pId, 3.1)) * 3.0)));
    float wt = fract(vSeed * 37.7 + 0.2);
    vec3 oak = (wt < 0.45 ? vec3(0.46, 0.30, 0.17) : wt < 0.65 ? vec3(0.27, 0.16, 0.10) : wt < 0.85 ? vec3(0.62, 0.47, 0.30) : vec3(0.42, 0.38, 0.34)) * grain * plankTone;
    albedo = mix(oak * 0.42, oak, seam);
    glossMask = 0.28 * seam;
/*WOOD*/
    indoorBounce = 1.0;
  } else if (matId == 10) {
    if (absLn.y > 0.55) {
      // Hero Interior: Warm recessed architectural LED ceiling light panels!
      albedo = vec3(0.98, 0.94, 0.84);
      emissive = vec3(1.55, 1.32, 0.96);
      indoorBounce = 1.0;
    } else {
      // Exterior Shop Fascia & Vertical Blade Signboard: colorful graphic Tokyo/HK neon sign (ZERO daytime white blowout!)
      float nightS = smoothstep(0.18, -0.06, sunH);
      vec3 neonHue = mix(colTrim * 1.35 + vec3(0.12), vec3(1.0, 0.22, 0.48), step(0.65, vSeed));
      vec2 gCell = floor(surfUv * vec2(2.6, 2.2));
      vec2 gLoc = fract(surfUv * vec2(2.6, 2.2));
      float h1 = bHash(gCell + vec2(vSeed * 19.0, 3.7));
      float h2 = bHash(gCell + vec2(vSeed * 31.0, 11.3));
      // Calligraphic horizontal + vertical glyph strokes inside each character cell
      float stH = step(abs(gLoc.y - (0.28 + 0.44 * h1)), 0.095) * step(0.16, gLoc.x) * step(gLoc.x, 0.84);
      float stV = step(abs(gLoc.x - (0.26 + 0.48 * h2)), 0.095) * step(0.14, gLoc.y) * step(gLoc.y, 0.86);
      float stH2 = step(abs(gLoc.y - (0.18 + 0.62 * h2)), 0.075) * step(0.22, gLoc.x) * step(gLoc.x, 0.78) * step(0.32, h1);
      float glyph = clamp(stH + stV + stH2, 0.0, 1.0);
      vec3 backing = neonHue * 0.14 + vec3(0.04, 0.045, 0.055);
      albedo = mix(backing, mix(neonHue, vec3(1.0, 0.96, 0.86), 0.32), glyph);
      emissive = mix(neonHue * 0.10, neonHue * 1.15 + vec3(0.18), glyph) * mix(0.28, 2.55, nightS);
    }
  } else if (matId >= 12) {
    indoorBounce = 1.0;
    // Everything on the shelves and desks: patterns in the plane of the face, plain on top
    vec2 q = surfUv + vec2(vSeed * 7.0, 0.0);
    bool side = absLn.y < 0.55;
    /*GOODS*/if (matId == 12) {
      // Packets, tins and bottles
      float shelf = floor(vLocal.y / 0.36);
      float w = 0.09 + 0.07 * bHash(vec2(floor(q.x / 1.3), shelf));
      vec2 c = vec2(floor(q.x / w), shelf);
      float h = bHash(c + 3.7), k = bHash(vec2(floor(c.x / 3.0), shelf + 9.1));
      vec3 a = 0.5 + 0.5 * cos(6.2832 * (k + vec3(0.0, 0.33, 0.67)));
      a = mix(a, vec3(0.92, 0.90, 0.84), step(0.72, k) * 0.8) * (0.75 + 0.35 * h);
      float f = fract(q.x / w), y = fract(vLocal.y / 0.36);
      float label = step(0.30, y) * step(y, 0.62);
      a = mix(vec3(dot(a, vec3(0.33))), a, 0.68);
      albedo = mix(a, mix(vec3(0.95), 1.0 - a, 0.35), label * 0.75 * step(0.15, f) * step(f, 0.85));
      albedo *= mix(0.25, 1.0, smoothstep(0.0, 0.10, min(f, 1.0 - f)));
      if (!side) albedo = a * 0.8;
      glossMask = 0.25;
    } else if (matId == 13) {
      // A screen with rows of text and a few charts
      vec2 g = q * vec2(26.0, 34.0);
      vec2 c = floor(g);
      float text = step(0.35, fract(g.y)) * step(bHash(vec2(floor(q.x * 5.0), c.y)), 0.72) * step(0.25, bHash(c + floor(uPlanetUpTime.w * 0.25)));
      vec3 hue = mix(vec3(0.20, 0.55, 0.95), vec3(0.25, 0.85, 0.65), step(0.5, bHash(floor(q * 2.3) + 1.3)));
      albedo = vec3(0.03, 0.05, 0.08);
      emissive = mix(vec3(0.05, 0.10, 0.18), hue * 1.05, text * 0.8);
      glossMask = 0.4;
    } else if (matId == 14) {
      albedo = vec3(0.80, 0.80, 0.78) * (1.0 + fineGrain * 0.4);
      glossMask = 0.18;
    } else if (matId == 15) {
      // Garments side by side; cushions and covers are one or two of them
      float c = floor(q.x / 0.11);
      float h = bHash(vec2(c, floor(vLocal.y / 1.9) + 2.0)), k = bHash(vec2(floor(c / 4.0), 5.5));
      vec3 a = 0.5 + 0.5 * cos(6.2832 * (k + 0.12 * h + vec3(0.05, 0.38, 0.70)));
      a = mix(a, vec3(dot(a, vec3(0.33))), 0.45) * (0.55 + 0.5 * h);
      float f = fract(q.x / 0.11);
      albedo = a * mix(0.45, 1.0, smoothstep(0.0, 0.25, min(f, 1.0 - f)));
      if (!side) albedo = a;
    } else if (matId == 16) {
      // Fruit and vegetables, one kind to a crate
      vec2 p = side ? q : vec2(vLocal.x, vLocal.z);
      float crate = floor(p.x / 0.46);
      float k = bHash(vec2(crate, 3.0 + floor(vLocal.y / 0.2)));
      vec3 a = k < 0.2 ? vec3(0.75, 0.10, 0.07) : k < 0.4 ? vec3(0.92, 0.46, 0.06) : k < 0.6 ? vec3(0.22, 0.48, 0.12) : k < 0.8 ? vec3(0.90, 0.74, 0.16) : vec3(0.36, 0.12, 0.30);
      vec2 g = fract(p / 0.092 + vec2(0.5 * mod(floor(p.y / 0.092), 2.0), 0.0)) - 0.5;
      float r = dot(g, g) * 4.0;
      albedo = a * mix(1.15, 0.30, smoothstep(0.15, 1.0, r)) * (0.85 + 0.3 * bHash(floor(p / 0.092)));
      float e = abs(fract(p.x / 0.46) - 0.5);
      albedo = mix(albedo, vec3(0.42, 0.29, 0.17), step(0.465, e));
    } else if (matId == 17) {
      albedo = vec3(0.86, 0.85, 0.82) * (0.95 + 0.08 * bVal2(q * 6.0));
    } else if (matId == 18) {
      float s = step(0.5, fract((q.x + q.y) * 3.2));
      albedo = side ? mix(vec3(0.07), vec3(0.90, 0.62, 0.05), s) : vec3(0.80, 0.55, 0.06);
      metalMask = 0.2;
    } else if (matId == 19) {
      // Cardboard with a strip of tape
      vec2 c = fract(q / vec2(0.56, 0.42));
      float edge = min(min(c.x, 1.0 - c.x), min(c.y, 1.0 - c.y));
      albedo = vec3(0.58, 0.43, 0.27) * (0.85 + 0.25 * bHash(floor(q / vec2(0.56, 0.42)))) * mix(0.55, 1.0, smoothstep(0.0, 0.05, edge));
      albedo = mix(albedo, vec3(0.74, 0.64, 0.46), step(abs(c.y - 0.5), 0.05));
    } else if (matId == 20) {
      vec2 g = abs(fract(q / 4.2) - 0.5);
      albedo = vec3(0.40, 0.41, 0.42) * (0.88 + 0.20 * bVal2(q * 1.3)) * mix(0.75, 1.0, smoothstep(0.0, 0.01, 0.5 - max(g.x, g.y)));
      glossMask = 0.2;
    } else if (matId == 21) {
      albedo = vec3(0.055, 0.06, 0.07);
      glossMask = 0.22;
    } else if (matId == 22) {
      float n = bVal2(q * 14.0 + absLn.xz * 5.0);
      albedo = mix(vec3(0.05, 0.16, 0.05), vec3(0.24, 0.44, 0.14), n);
    } else if (matId == 23) {
      albedo = vec3(0.30, 0.35, 0.37) * (0.92 + 0.12 * bVal2(vec2(q.x * 2.0, q.y * 40.0)));
      metalMask = 0.5;
      glossMask = 0.3;
    } else if (matId == 25) {
/*PICTURE*/      // Pictures and posters: fields of colour, a landscape or rings, in a dark frame
      vec2 c = vec2(floor(q.x / 1.3), floor(vLocal.y / 3.0));
      float h = bHash(c + 2.1), k = bHash(c + 8.4);
      vec3 a = 0.5 + 0.5 * cos(6.2832 * (h + vec3(0.0, 0.18, 0.42)));
      vec3 b = 0.5 + 0.5 * cos(6.2832 * (k + vec3(0.1, 0.40, 0.62)));
      float wave = bVal2(q * vec2(3.0, 1.0) + h * 40.0);
      float m = k < 0.35 ? step(wave, fract(vLocal.y / 1.1)) : k < 0.7 ? step(0.5, fract(length(fract(q / 1.3) - 0.5) * 6.0)) : bVal2(q * 5.0 + h * 9.0);
      albedo = mix(a, b, m) * 0.75;
/*PICTURE_END*/    } else if (matId == 26) {
      float hue = fract(vSeed * 17.9);
      vec3 a = hue < 0.3 ? vec3(0.42, 0.12, 0.12) : hue < 0.55 ? vec3(0.14, 0.22, 0.36) : hue < 0.8 ? vec3(0.34, 0.33, 0.30) : vec3(0.18, 0.32, 0.24);
      float d = step(0.5, fract((abs(fract(q.x * 1.6) - 0.5) + q.y * 1.6) * 2.0));
      albedo = a * mix(0.82, 1.15, d) * (0.9 + 0.2 * bVal2(q * 40.0));
    } else if (matId == 27) {
      // Mirror: the brighter the more it is looked at from the side
      albedo = vec3(0.42, 0.47, 0.50);
      metalMask = 0.9;
      glossMask = 0.9;
      emissive = vec3(0.10, 0.11, 0.12) * (0.6 + 0.4 * bVal2(q * 1.4 + V.xy * 2.0));
    } else if (matId == 28) {
      vec3 hue = 0.5 + 0.5 * cos(6.2832 * (fract(vSeed * 11.3) + 0.35 * bHash(floor(q * 0.9)) + vec3(0.0, 0.33, 0.67)));
      albedo = hue * 0.5;
      emissive = hue * 0.85 + 0.08;
    } else if (matId == 29) {
      // Floors: planks, stone tiles, chequers, carpet squares or straw mats
      float fk = fract(vSeed * 29.3 + 0.07);
/*MATS*/      if (fk < 0.26) {
        float id = floor(q.x * 6.0);
        float along = q.y * 0.7 + bHash(vec2(id, 1.0)) * 3.0;
        vec3 w = mix(vec3(0.50, 0.35, 0.21), vec3(0.24, 0.16, 0.11), step(0.13, fk));
        albedo = w * (0.82 + 0.30 * bHash(vec2(id, floor(along)))) * mix(1.0, step(0.05, fract(q.x * 6.0)) * step(0.02, fract(along)), microFade * 0.6);
        glossMask = 0.25;
      } else if (fk < 0.46) {
        vec2 g = fract(q * 1.5);
        float e = min(min(g.x, 1.0 - g.x), min(g.y, 1.0 - g.y));
        albedo = mix(vec3(0.62, 0.60, 0.56), vec3(0.34, 0.36, 0.38), step(0.36, fk)) * (0.9 + 0.2 * bVal2(q * 3.0)) * mix(0.7, 1.0, step(0.015, e));
        glossMask = 0.42;
      } else if (fk < 0.62) {
        float ch = mod(floor(q.x * 2.0) + floor(q.y * 2.0), 2.0);
        vec3 w = mix(vec3(0.46, 0.14, 0.12), vec3(0.12, 0.14, 0.16), step(0.54, fk));
        albedo = mix(vec3(0.76, 0.74, 0.69), w, ch);
        glossMask = 0.40;
      } else if (fk < 0.86) {
        vec2 c = floor(q * 2.0);
        vec3 w = fk < 0.70 ? vec3(0.20, 0.26, 0.34) : fk < 0.78 ? vec3(0.36, 0.34, 0.31) : vec3(0.28, 0.17, 0.19);
        albedo = w * (0.90 + 0.18 * bHash(c)) * (0.86 + 0.28 * bVal2(q * 55.0));
      } else {
        vec2 g = vec2(q.x / 0.9, q.y / 1.8);
        float bord = step(0.45, abs(fract(g.x) - 0.5));
        albedo = mix(vec3(0.56, 0.55, 0.34) * (0.88 + 0.16 * step(0.5, fract(q.y * 28.0)) * microFade), vec3(0.12, 0.16, 0.12), bord);
      }
    } else if (matId == 30) {
      // Attract screens of the machines
      float tm = floor(uPlanetUpTime.w * 6.0);
      vec2 c = floor(vec2(q.x, vLocal.y) * 22.0);
      float m = floor(q.x / 0.9);
      vec3 hue = 0.5 + 0.5 * cos(6.2832 * (bHash(vec2(m, 3.0)) + vec3(0.0, 0.33, 0.67)));
      float dots = step(0.80, bHash(vec2(c.x + floor(tm * 0.5), c.y)));
      float ship = step(abs(fract(vLocal.y * 1.9 + tm * 0.07) - 0.5), 0.07);
      albedo = vec3(0.03);
      emissive = hue * (0.18 + 0.9 * dots) + (vec3(1.0) - hue) * ship * 0.7;
    } else if (matId == 31) {
      albedo = vec3(0.95, 0.88, 0.74);
      emissive = vec3(1.25, 1.02, 0.70);
    } else {
      // Books and files
      float shelf = floor(vLocal.y / 0.36);
      float c = floor(q.x / 0.043);
      float h = bHash(vec2(c, shelf));
      vec3 a = 0.5 + 0.5 * cos(6.2832 * (h * 0.9 + vec3(0.0, 0.25, 0.45)));
      albedo = mix(a * 0.55, vec3(0.80, 0.76, 0.66), step(0.7, bHash(vec2(shelf, c))));
      albedo *= mix(0.3, 1.0, smoothstep(0.0, 0.2, fract(q.x / 0.043)));
      if (!side) albedo = vec3(0.86, 0.85, 0.82);
    }
  } else {
    // Hero Interior (`matId == 11`): Dark walnut / upholstered lounge furniture & shop counters!
    vec3 furnCol = (zone == 0) ? vec3(0.20, 0.24, 0.30)
                 : ((zone == 1) ? vec3(0.44, 0.22, 0.16)
                 : ((zone == 3) ? vec3(0.52, 0.38, 0.20) : vec3(0.24, 0.34, 0.26)));
    vec3 dye = 0.5 + 0.5 * cos(6.2832 * (fract(vSeed * 43.1) + vec3(0.0, 0.30, 0.58)));
    furnCol = mix(furnCol, dye * 0.42 + 0.03, 0.75);
    albedo = furnCol * (0.94 + 0.12 * bVal2(surfUv * 5.0));
/*CLOTH*/    indoorBounce = 1.0;
  }

/*WALL*/
  if (style == 6 && matId <= 5 && absLn.y < 0.55) {
    float pxM = camDist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0);
    bool farT = uFarMode > 0.5;
    bool heroT = uFarMode < -0.5;
    float g6 = 0.0;
    vec3 a6 = farT ? colWall : albedo;
    vec3 e6 = cyberFacade(surfUv + vec2(vSeed * 60.0, 0.0), vSeed, pxM, !heroT && (matId == 1 || matId == 3 || ((matId == 2 || matId == 5) && vLocal.y > 4.0)), farT, a6, g6);
    float n6 = smoothstep(0.16, -0.06, sunH);
    if (matId == 3 && heroT) {
      emissive = emissive * 0.8 + e6 * mix(0.06, 1.0, n6);
    } else {
      albedo = a6;
      glassMask = g6;
      emissive = e6 * mix(0.07, 1.30, n6);
    }
  }

  float ndl = max(dot(N, sunDir), 0.0);
  // Push Hero recessed glass shadow sample `+0.68m` outward past its frame/cornice AND fade out
  // shadow-map sampling on grazing-angle faces (`ndl < 0.28`) -> ZERO diagonal shadow-acne flicker on upper windows!
  float shadowNdl = smoothstep(0.06, 0.28, ndl);
  vec3 shadowPos = (uFarMode < -0.5 && matId == 3) ? (vWorld + N * 0.68) : vWorld;
  float rawSunVis = (uFarMode < 0.5 && ndl > 0.04 && sunH > -0.06) ? sampleSunShadow(shadowPos, N, sunDir) : 1.0;
  float sunVis = mix(1.0, rawSunVis, shadowNdl);
  vec3 H = normalize(sunDir + V);
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);
  float specPow = mix(22.0, 48.0, max(max(glassMask, metalMask), glossMask));
  float specStr = 0.06 + 0.48 * glassMask + 0.34 * metalMask + 0.28 * glossMask;
  float spec = min(pow(max(dot(N, H), 0.0), specPow) * specStr * smoothstep(0.04, 0.24, ndl) * sunVis, 1.35);
  vec3 skyRefl = vAmbSky * (0.28 + 0.85 * fresnel) * (glassMask + 0.45 * metalMask + 0.32 * glossMask);

  // Combine baked corner voxel AO with gentle ground-contact height AO (preserve indoor ceiling brightness!)
  float groundAo = mix(clamp(0.64 + 0.36 * clamp(vLocal.y / 10.0, 0.0, 1.0), 0.54, 1.0), 1.0, indoorBounce);
  float ao = voxelAo * groundAo;
  // Warm interior architectural lighting fill so rooms glow invitingly even away from direct sunbeams!
  vec3 warmIndoor = vec3(0.32, 0.275, 0.215) * indoorBounce * (0.55 + 0.45 * ao);
  // Real-time 3D streetlamp & neon illumination + warm urban street-level night bounce on lower floors!
  float nightCity = smoothstep(0.18, -0.06, sunH);
  // (lights are gathered within 185 m of the camera, so farther walls cannot receive any)
  vec3 cityDirect = (uFarMode < 0.5 && camDist < 240.0)
    ? evalCityLights(vWorld, N, V, mix(0.84, 0.24, max(glassMask, glossMask)), albedo)
    : vec3(0.0);
/*WALLED*/  float lowFloorBounce = (1.0 - smoothstep(2.0, 22.0, vLocal.y)) * (1.0 - indoorBounce) * nightCity;
  vec3 streetGlow = albedo * vec3(0.34, 0.22, 0.10) * lowFloorBounce * (zone == 0 ? 0.65 : 0.36);
  if (style == 6) {
    // Coloured sky-glow from the neon canyon instead of sodium-orange bounce
    streetGlow = albedo * mix(vec3(0.10, 0.28, 0.52), vec3(0.46, 0.10, 0.44), s2) * (0.18 + 0.55 * lowFloorBounce) * nightCity * (1.0 - indoorBounce);
  }
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky * ao + warmIndoor) + vSunLit * spec + skyRefl + cityDirect + streetGlow + emissive;
/*LIGHT*/
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
        .replace("/*PICTURE*/", if town_shaders::real() { "{\n/*NEW*/}\nif (false) {" } else { "{" })
        .replace("/*NEW*/", town_shaders::PICTURE_GLSL)
        .replace("/*PICTURE_END*/", "}\n")
        .replace("/*STONE*/", town_shaders::either(town_shaders::STONE_GLSL, ""))
        .replace("/*MATS*/", town_shaders::either("      // Straw mats are for the houses of the east\n      if (fk >= 0.86 && (culture != 1 || zone == 0)) fk -= 0.60;\n      if (zone == 0 && fk > 0.46 && fk < 0.62) fk += 0.20;\n", ""))
        .replace("/*WALLED*/", town_shaders::either("  // Walls keep the lamps of the street outside, also from the pillars within\n  if (matId <= 2 && uFarMode < -0.5 && vMatAo.x - float(matId) > 0.02) indoorBounce = 1.0;\n  cityDirect *= 1.0 - 0.90 * indoorBounce;\n", ""))
        .replace("/*WOOD*/", town_shaders::either(town_shaders::WOOD_GLSL, ""))
        .replace("/*CLOTH*/", town_shaders::either(town_shaders::CLOTH_GLSL, ""))
        .replace("/*GOODS*/", town_shaders::either(town_shaders::GOODS_GLSL, ""))
        .replace("/*WALL*/", town_shaders::either(town_shaders::WALL_GLSL, ""))
        .replace("/*LIGHT*/", &if town_shaders::real() { format!("{}{}", town_shaders::LIGHT_GLSL, town_shaders::INDOORS_GLSL) } else { String::new() })
    )
}

/// 3D Organic Road, Inter-City Expressway & Elevated River Viaduct Vertex Shader (9-float stride).
pub fn road_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec2 aUKind;\n\
         layout(location = 3) in float aV;\n\
         {FRAME_UBO_GLSL}\n\
         uniform vec3 uCellOffset;\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vUvKind;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vFarAlpha;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{OVER_GROUND_GLSL}\n{}",
        r#"
void main() {
  vec3 wPos = aPos + uCellOffset;
  float dist = distance(uCamPosAlt.xyz, wPos);
  float farAlpha = 1.0 - smoothstep(8200.0, 11200.0, dist);

  vec3 up = uPlanetUpTime.xyz;
  vec3 sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm);

  vWorld = wPos;
  vNormal = normalize(aNormal);
  vUvKind = vec3(aUKind.x, aV, aUKind.y);
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.08 + 0.92 * dayAmt) + nightLight(normalize(vNormal), dayAmt);
  vFarAlpha = farAlpha;
  gl_Position = uViewProj * vec4(overCoarseGround(wPos), 1.0);
}
"#
    )
}

/// 3D Organic Road, 4-Lane Inter-City Expressway & Concrete Viaduct Bridge Fragment Shader:
/// - `kind 0`: Local neighborhood street (asphalt + concrete curbs/sidewalks)
/// - `kind 1`: Major urban arterial (dark asphalt + dashed yellow center + white shoulders + sidewalks)
/// - `kind 2`: Inter-city 4-lane Expressway (double-yellow median + dashed white lanes + concrete barriers)
/// - `kind 3`: Architectural concrete viaduct bridge girders, safety parapets, piers & road skirts
pub fn road_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vUvKind;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vFarAlpha;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{MATERIAL_GLSL}\n{}\n{}\n{}",
        town_shaders::either(town_shaders::PATTERN_GLSL, ""),
        town_shaders::either(town_shaders::BOUNCE_GLSL, ""),
        r#"
void main() {
  if (vFarAlpha < 0.01) discard;
  if (vFarAlpha < 0.995) {
    float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    if (dither >= vFarAlpha) discard;
  }

  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 sunDir = uSunDirInt.xyz;
  float u = vUvKind.x;
  float vM = vUvKind.y;
  int kind = int(floor(vUvKind.z + 0.5));
  float au = abs(u);

  vec3 dp = vWorld + uOriginModMobile.xyz;
  float grit = (pNoise3Grad(dp * 0.65, 4096.0).x - 0.5) * 0.16;
  vec3 asphalt = vec3(0.105, 0.112, 0.122) * (1.0 + grit);
  vec3 concrete = vec3(0.46, 0.45, 0.43) * (1.0 + grit * 0.8);
  vec3 paintY = vec3(0.86, 0.68, 0.16);
  vec3 paintW = vec3(0.86, 0.87, 0.85);

/*ROAD*/
  vec3 albedo = asphalt;
  float rough = 0.58;

  float camDist = distance(uCamPosAlt.xyz, vWorld);
  if (kind == 10) {
    // Lawn of a park (metres across and ahead), with a gravel path leading to a round place
    float path = min(abs(u) - 1.05 + max(-vM - 3.0, 0.0) * 4.0, length(vec2(u, vM + 4.4)) - 3.1);
    float gravel = 1.0 - smoothstep(-0.03, 0.03, path);
    float edging = 1.0 - smoothstep(0.05, 0.09, abs(path - 0.06));
    float blades = pNoise3Grad(dp * 3.1, 4096.0).x;
    float tone = pNoise3Grad(dp * 0.21, 1024.0).x;
    float mown = smoothstep(-0.25, 0.25, sin(vM * 2.2)) * 0.10;
    vec3 lawn = mix(vec3(0.105, 0.215, 0.050), vec3(0.185, 0.300, 0.080), clamp(tone * 0.6 + blades * 0.45, 0.0, 1.0)) * (0.95 + mown);
    float pebble = pNoise3Grad(dp * 9.0, 4096.0).x;
    vec3 grit2 = vec3(0.47, 0.42, 0.33) * (0.80 + 0.40 * mix(0.5, pebble, 1.0 - smoothstep(20.0, 60.0, camDist)));
    albedo = mix(lawn, grit2, gravel);
    albedo = mix(albedo, vec3(0.50, 0.48, 0.44), edging);
    rough = 0.92;
  } else if (kind == 9) {
    // Striped Asphalt Parking Lot (`駐車場`): painted white bay lines, wheel-stop bar & accessible stall!
    float fu = fract(u);
    float inBay = smoothstep(0.24, 0.28, vM) * (1.0 - smoothstep(0.92, 0.96, vM));
    float stallDiv = (1.0 - smoothstep(0.04, 0.075, min(fu, 1.0 - fu))) * inBay;
    float backLine = smoothstep(0.91, 0.935, vM) * (1.0 - smoothstep(0.965, 0.99, vM));
    float wheelStop = smoothstep(0.81, 0.835, vM) * (1.0 - smoothstep(0.865, 0.89, vM))
                    * smoothstep(0.16, 0.22, fu) * (1.0 - smoothstep(0.78, 0.84, fu));
    float blueStall = (1.0 - step(0.96, u)) * smoothstep(0.32, 0.36, vM) * (1.0 - smoothstep(0.80, 0.84, vM))
                    * smoothstep(0.12, 0.16, fu) * (1.0 - smoothstep(0.84, 0.88, fu));
    albedo = asphalt * 0.94;
    albedo = mix(albedo, vec3(0.14, 0.38, 0.72), blueStall * 0.42);
    albedo = mix(albedo, paintW, clamp(stallDiv + backLine, 0.0, 1.0) * 0.90);
    albedo = mix(albedo, concrete * 1.18, wheelStop * 0.88);
    rough = mix(0.56, 0.72, clamp(stallDiv + wheelStop, 0.0, 1.0));
  } else if (kind == 8) {
    // Charming Stone-Paved Residential Alley / Walkway (`路地`): interlocking paver blocks + dark stone border curbs!
    float curb = smoothstep(0.82, 0.90, au);
    float tileX = abs(fract(u * 2.5 + 0.5 * floor(vM * 0.9)) - 0.5);
    float tileY = abs(fract(vM * 0.9) - 0.5);
    float seam = 1.0 - 0.14 * max(smoothstep(0.42, 0.49, tileX), smoothstep(0.42, 0.49, tileY));
    vec3 paver = vec3(0.52, 0.50, 0.46) * (1.0 + grit * 0.85) * seam;
    vec3 edgeCurb = vec3(0.36, 0.36, 0.35) * (1.0 + grit * 0.6);
    albedo = mix(paver, edgeCurb, curb);
    rough = mix(0.76, 0.86, curb);
  } else if (kind == 7) {
    // Roundabout Landscaped Central Island: curbed stone rim + manicured park grass + center plaza medallion!
    float rim = smoothstep(0.78, 0.86, au);
    float centerStone = 1.0 - smoothstep(0.22, 0.34, au);
    vec3 lawn = mix(vec3(0.14, 0.28, 0.085), vec3(0.19, 0.34, 0.105), 0.5 + 0.5 * grit * 4.0);
    vec3 plaza = vec3(0.42, 0.41, 0.38) * (1.0 + grit * 0.7);
    albedo = mix(lawn, plaza, clamp(centerStone + rim, 0.0, 1.0));
    rough = mix(0.88, 0.76, clamp(centerStone + rim, 0.0, 1.0));
  } else if (kind == 6) {
    // Roundabout Circular Roadway (`|u|` in 0..1 radially from inner island curb to outer asphalt edge):
    // Positive `u` = curbed outer arc (solid white edge line); negative `u` = entry mouth (dashed white yield line!)
    float inCurb = 1.0 - smoothstep(0.04, 0.09, au);
    float edgeIn = smoothstep(0.10, 0.13, au) * (1.0 - smoothstep(0.15, 0.18, au));
    float edgeOut = smoothstep(0.86, 0.89, au) * (1.0 - smoothstep(0.92, 0.95, au));
    if (u < 0.0) {
      edgeOut *= step(0.45, fract(vM * 0.45));
    }
    float laneDash = smoothstep(0.47, 0.50, au) * (1.0 - smoothstep(0.54, 0.57, au))
                   * step(0.45, fract(vM * 0.14));
    albedo = mix(asphalt, concrete * 1.08, inCurb);
    albedo = mix(albedo, paintW, clamp(edgeIn + edgeOut + laneDash, 0.0, 1.0) * 0.88);
    rough = mix(0.54, 0.82, inCurb);
  } else if (kind == 5) {
    // Modular Junction Zebra Crosswalk + White Stop Line (`u` in -1..1 across asphalt, `v` in 0..1 from socket inward):
    float stopLine = smoothstep(0.04, 0.07, vM) * (1.0 - smoothstep(0.14, 0.17, vM)) * (1.0 - smoothstep(0.92, 0.98, au));
    float zebraBand = smoothstep(0.26, 0.30, vM) * (1.0 - smoothstep(0.84, 0.88, vM));
    float zebraBars = step(0.44, fract(u * 4.0 + 0.22)) * (1.0 - smoothstep(0.86, 0.92, au));
    float paintMask = clamp(stopLine + zebraBand * zebraBars, 0.0, 1.0);
    albedo = mix(asphalt, paintW, paintMask * 0.88);
    rough = mix(0.54, 0.66, paintMask);
  } else if (kind == 4) {
    // Slope-conforming Asphalt Intersection Plaza: 100% seamless albedo & roughness match with arterial asphalt!
    albedo = asphalt;
    rough = 0.54;
  } else if (kind == 3) {
    // Concrete bridge piers, box girders, parapets & curb skirts with subtle formwork joint seams
    float joint = 1.0 - 0.10 * smoothstep(0.92, 1.0, abs(sin(vM * 0.25)));
    albedo = vec3(0.44, 0.43, 0.41) * (1.0 + grit * 0.9) * joint;
    rough = 0.82;
  } else if (kind == 2) {
    // Inter-City 4-Lane Expressway: crisp double-yellow median + dashed white lane lines + white shoulders + barrier strip
    float barrier = smoothstep(0.86, 0.90, au);
    float shoulder = smoothstep(0.76, 0.79, au) * (1.0 - smoothstep(0.83, 0.85, au));
    float laneDash = smoothstep(0.39, 0.42, au) * (1.0 - smoothstep(0.47, 0.50, au))
                   * step(0.45, fract(vM * 0.085));
    float dblYellow = smoothstep(0.015, 0.030, au) * (1.0 - smoothstep(0.065, 0.085, au));
    albedo = mix(asphalt * 0.88, concrete * 1.10, barrier);
    albedo = mix(albedo, paintW, clamp(shoulder + laneDash, 0.0, 1.0) * 0.90);
    albedo = mix(albedo, paintY, dblYellow * 0.95);
    rough = mix(0.48, 0.80, barrier);
  } else if (kind == 1) {
    // Major Urban Arterial Boulevard: asphalt + granite curb + tiled concrete sidewalks + yellow tactile guide strip (`点字ブロック`)!
    float walk = smoothstep(0.68, 0.72, au);
    float curbShadow = smoothstep(0.66, 0.685, au) * (1.0 - smoothstep(0.685, 0.71, au));
    float curbTop = smoothstep(0.685, 0.705, au) * (1.0 - smoothstep(0.725, 0.745, au));
    float swTile = 1.0 - 0.11 * max(
      smoothstep(0.44, 0.49, abs(fract(vM * 0.75) - 0.5)),
      smoothstep(0.44, 0.49, abs(fract((au - 0.70) * 6.0) - 0.5))
    );
    float tactileY = smoothstep(0.785, 0.800, au) * (1.0 - smoothstep(0.835, 0.850, au));
    vec3 swCol = concrete * 1.12 * swTile;
    swCol = mix(swCol, paintY * 0.96, tactileY * 0.82);
    swCol = mix(swCol, concrete * 1.24, curbTop * 0.65);
    float edgeW = smoothstep(0.61, 0.635, au) * (1.0 - smoothstep(0.655, 0.675, au));
    float dashY = (1.0 - smoothstep(0.030, 0.055, au)) * step(0.38, fract(vM * 0.11));
    albedo = mix(asphalt, swCol, walk);
    albedo *= 1.0 - curbShadow * 0.34;
    albedo = mix(albedo, paintW, edgeW * 0.84);
    albedo = mix(albedo, paintY, dashY * 0.92);
    rough = mix(0.54, 0.80, walk);
  } else {
    // Local Neighborhood Street: weathered asphalt + crisp granite curb + tiled pedestrian sidewalks on BOTH sides!
    float walk = smoothstep(0.61, 0.65, au);
    float curbShadow = smoothstep(0.59, 0.615, au) * (1.0 - smoothstep(0.615, 0.64, au));
    float curbTop = smoothstep(0.615, 0.635, au) * (1.0 - smoothstep(0.66, 0.68, au));
    float swTile = 1.0 - 0.10 * max(
      smoothstep(0.44, 0.49, abs(fract(vM * 0.82) - 0.5)),
      smoothstep(0.44, 0.49, abs(fract((au - 0.63) * 4.5) - 0.5))
    );
    vec3 swCol = concrete * 1.12 * swTile;
    swCol = mix(swCol, concrete * 1.24, curbTop * 0.60);
    float edgeW = smoothstep(0.55, 0.575, au) * (1.0 - smoothstep(0.59, 0.608, au));
    float dashW = (1.0 - smoothstep(0.025, 0.048, au)) * step(0.52, fract(vM * 0.14));
    albedo = mix(asphalt * 1.12, swCol, walk);
    albedo *= 1.0 - curbShadow * 0.32;
    albedo = mix(albedo, paintW, clamp(dashW * 0.58 + edgeW * 0.65, 0.0, 1.0));
    rough = mix(0.60, 0.82, walk);
  }

  // Signs of use, as far as they can be made out: wheel tracks, mended patches, cracks, manholes, drains
  float wearW = 1.0 - smoothstep(38.0, 75.0, camDist);
  if (wearW > 0.01 && (kind <= 2 || kind == 4)) {
    float hw = kind == 0 ? 4.9 : (kind == 1 ? 7.4 : 9.5);
    float lane = kind == 0 ? 0.30 : (kind == 1 ? 0.34 : 0.44);
    float road = kind == 4 ? 1.0 : 1.0 - smoothstep(kind == 0 ? 0.53 : (kind == 1 ? 0.60 : 0.74), kind == 0 ? 0.56 : (kind == 1 ? 0.62 : 0.77), au);
    vec2 q = kind == 4 ? dp.xz : vec2(u * hw, vM);
    float wear = 0.0;
    if (kind != 4) {
      float track = abs(abs(q.x) - lane * hw);
      wear += 0.10 * (1.0 - smoothstep(0.10, 0.42, abs(track - 0.78)));
      wear -= 0.09 * (1.0 - smoothstep(0.0, 0.45, track));
      // Patches: one stretch in three has one
      float seg = floor(vM / 11.0);
      vec4 h = fract(sin(seg * vec4(12.9898, 78.233, 37.719, 91.17) + hw) * 43758.5453);
      vec2 c = vec2((h.x - 0.5) * hw * 0.8, (seg + 0.3 + 0.4 * h.y) * 11.0);
      vec2 e = abs(q - c) - vec2(0.5 + h.z * 0.9, 0.8 + h.w * 2.4);
      float d = max(e.x, e.y);
      if (h.y < 0.36) {
        wear += (h.z - 0.62) * 0.30 * (1.0 - smoothstep(-0.02, 0.02, d));
        wear -= 0.30 * (1.0 - smoothstep(0.03, 0.06, abs(d)));
      }
      // Manholes with a cast pattern
      float ms = floor(vM / 23.0);
      vec2 mh = fract(sin(ms * vec2(41.31, 17.77) + hw) * 24634.6345);
      vec2 mq = q - vec2((mh.x - 0.5) * hw * 0.55, (ms + 0.2 + 0.6 * mh.y) * 23.0);
      float mr = length(mq);
      if (mr < 0.45 && road > 0.5) {
        float disc = 1.0 - smoothstep(0.31, 0.33, mr);
        float rim = 1.0 - smoothstep(0.02, 0.035, abs(mr - 0.35));
        float ribs = step(0.5, fract(mq.x * 9.0)) + step(0.5, fract(mq.y * 9.0));
        vec3 iron = vec3(0.15, 0.145, 0.14) * (0.78 + 0.32 * mod(ribs, 2.0));
        albedo = mix(albedo, iron, disc * wearW);
        albedo = mix(albedo, vec3(0.045), rim * wearW);
      }
      // Drains in the gutter
      float gx = au * hw - (kind == 0 ? 2.86 : (kind == 1 ? 4.78 : 7.0));
      float gy = fract(vM / 17.0) * 17.0 - 8.5;
      if (abs(gx) < 0.17 && abs(gy) < 0.32) {
        float slots = step(0.45, fract(gy * 11.0));
        albedo = mix(albedo, mix(vec3(0.03), vec3(0.20, 0.20, 0.20), slots), wearW);
        wear = 0.0;
      }
    }
    // Dirt: oil on the road, stains on the pavement
    float soil = 0.5 - grit * (1.0 / 0.16);
    wear -= 0.16 * smoothstep(0.60, 0.80, soil);
    // Cracks, jagged and thin, on worn stretches only and close by
    float crackW = road * (1.0 - smoothstep(12.0, 32.0, camDist)) * smoothstep(0.50, 0.40, soil);
    if (crackW > 0.02) {
      float n = pNoise3Grad(dp * 0.13, 1024.0).x + 0.007 * sin(q.x * 9.0 + 2.0 * sin(q.y * 4.3)) + 0.004 * sin(q.y * 17.0) + grit * 0.04;
      wear -= 0.26 * (1.0 - smoothstep(0.0008, 0.0035, abs(n - 0.5))) * crackW;
    }
    albedo *= 1.0 + wear * wearW * road;
    float dirt = smoothstep(0.62, 0.78, soil);
    albedo *= 1.0 - 0.14 * dirt * wearW * (1.0 - road);
  }
/*PAVING*/
  float ndl = max(dot(N, sunDir), 0.0);
  // Skip shadow-map lookup on distant roads (> 1.15 km, outside C0/C1 shadow cascades!)
  float sunVis = (ndl > 0.001 && camDist < 1150.0) ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
  vec3 H = normalize(sunDir + V);
/*GLOSS*/

  // Dynamic 3D streetlamp pools + Kabukicho / Hong Kong rain-damp wet asphalt neon mirror reflections at dusk/night!
  float night = smoothstep(0.18, -0.06, dot(uPlanetUpTime.xyz, sunDir));
  float damp = 0.0;
  if (night > 0.005) {
    float effRough = rough;
    float wetPuddle = 0.0;
    if (kind != 3 && kind != 7) {
      float pA = pNoise3Grad(dp * 0.11, 512.0).x;
      damp = pA;
      float pB = pNoise3Grad(dp * 0.38, 1024.0).x;
      wetPuddle = smoothstep(0.40, 0.72, pA * 0.64 + pB * 0.36) * night;
      // Wet asphalt darkens diffuse slightly & drops roughness into crisp glossy neon reflection mirror!
      col *= (1.0 - 0.30 * wetPuddle);
      effRough = mix(rough, 0.065, wetPuddle * 0.92);
    }
    vec3 cityLit = evalCityLights(vWorld, N, V, effRough, albedo);
    col += cityLit * (1.0 + 0.85 * wetPuddle);
    if (kind != 3 && kind != 7) {
      float poolPeriod = (kind == 1 || kind == 2) ? 34.0 : 44.0;
      float phase = abs(fract(vM / poolPeriod) - 0.5) * 2.0;
      float pool = pow(1.0 - smoothstep(0.0, 0.90, phase), 1.8);
      // From afar the lamps merge into glowing lines
      float farBoost = mix(0.14, 1.10, smoothstep(95.0, 320.0, camDist)) + 3.4 * smoothstep(400.0, 1500.0, camDist);
      vec3 lampTint = (kind == 1 || kind == 2 || kind == 6) ? vec3(1.00, 0.82, 0.52) : vec3(1.00, 0.68, 0.30);
      col += (albedo * 1.10 + vec3(0.03, 0.022, 0.01)) * lampTint * (0.18 + 0.82 * pool) * night * farBoost;

      // Grazing-angle rain-damp wet pavement neon reflection streaks (stretched along view ray!)
      if (wetPuddle > 0.02 && camDist < 260.0) {
        float fresW = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.8);
        float streakN = pNoise3Grad(dp * vec3(0.42, 0.42, 0.42) + V * 1.8, 1024.0).x;
        float ripple = smoothstep(0.32, 0.82, streakN);
        float huePick = pNoise3Grad(dp * 0.055, 256.0).x;
        vec3 neonRefl = (huePick < 0.33) ? vec3(0.12, 0.82, 1.00)
                      : ((huePick < 0.66) ? vec3(1.00, 0.22, 0.58) : vec3(1.00, 0.62, 0.16));
        float nearUrbanFade = 1.0 - smoothstep(140.0, 260.0, camDist);
        float localGlow = clamp(length(cityLit) * 2.2 + 0.22 * pool, 0.0, 1.35);
        col += neonRefl * wetPuddle * fresW * (0.35 + 0.65 * ripple) * localGlow * nearUrbanFade * 0.62;
      }
    }
  }
  if (uCity.x > 0.05 && night > 0.02 && camDist < 420.0 && kind != 3 && kind != 7) {
    // Wet asphalt stretches every light into a long streak pointing at the viewer. Compare the mirrored
    // view ray with each light in azimuth (tight) and elevation (loose) instead of a round highlight.
    vec3 up = uPlanetUpTime.xyz;
    float n1 = pNoise3Grad(dp * 0.9, 4096.0).x - 0.5;
    vec3 R = reflect(-V, normalize(N + vec3(n1, pNoise3Grad(dp * 1.7 + 5.0, 4096.0).x - 0.5, 0.0) * 0.05));
    float rUp = dot(R, up);
    vec3 rH = normalize(R - up * rUp);
    float fres = 0.02 + 0.98 * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0);
    float wet = mix(0.30, 1.0, smoothstep(0.36, 0.62, damp));
    vec3 streaks = vec3(0.0);
    int cnt = int(uCityLightMeta.x + 0.5);
    for (int i = 0; i < 16; i++) {
      if (i >= cnt) break;
      vec3 L = uCityLightPosRad[i].xyz + up * 2.5 - vWorld;
      float lUp = dot(L, up);
      vec3 lh = L - up * lUp;
      float lhd = max(length(lh), 1.0);
      float az = 1.0 - clamp(dot(lh / lhd, rH), -1.0, 1.0);
      float el = (lUp / lhd - rUp) / 0.55;
      streaks += uCityLightCol[i].rgb * uCityLightCol[i].w * exp(-az * 900.0 * clamp(lhd / 25.0, 0.4, 2.5) - el * el) / (1.0 + lhd * 0.025);
    }
    // Lights too far away to be tracked individually: fixed bearings, visible only at grazing angles
    vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 east = normalize(cross(refA, up));
    float brg = atan(dot(rH, cross(up, east)), dot(rH, east)) * 26.0;
    float bh = fract(sin(floor(brg) * 91.7) * 43758.5453);
    vec3 hue = (bh < 0.75) ? vec3(1.0, 0.07, 0.50) : ((bh < 0.92) ? vec3(0.05, 0.72, 1.0) : vec3(1.0, 0.50, 0.12));
    streaks += hue * step(0.52, bh) * smoothstep(0.5, 0.15, abs(fract(brg) - 0.5)) * smoothstep(0.42, 0.10, rUp) * 0.55;
    col += (streaks * 0.75 + vec3(0.030, 0.050, 0.110)) * fres * wet * uCity.x * night * (0.75 + n1) * (1.0 - smoothstep(220.0, 420.0, camDist));
  }
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
        .replace("/*ROAD*/", town_shaders::either(town_shaders::ROAD_GLSL, ""))
        .replace("/*GLOSS*/", town_shaders::either(town_shaders::ROAD_GLOSS_GLSL, "  float spec = pow(max(dot(N, H), 0.0), mix(36.0, 12.0, rough)) * mix(0.24, 0.05, rough) * ndl * sunVis;\n  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky/*BOUNCE*/) + vSunLit * spec;"))
        .replace("/*PAVING*/", town_shaders::either(town_shaders::PAVING_GLSL, ""))
        .replace("/*BOUNCE*/", town_shaders::either(" * vec3(0.96, 0.92, 0.86) + offTheStreet(N, uPlanetUpTime.xyz, sunDir, vSunLit) * 0.7", ""))
    )
}

/// People (`seamoon_core::person`): which parts of the mesh somebody wears, how their limbs swing, and colours.
const PERSON_GLSL: &str = r#"
int personBits(float code, int at, int mask) { return (int(code + 0.5) >> at) & mask; }

bool personPart(float shown, float code) {
  if (shown < 0.5) return true;
  int s = int(shown + 0.5);
  int f = s >> 5;
  // In a space suit there are trousers, and nothing on the head but the helmet
  bool suit = personBits(code, 22, 1) == 1;
  if (f == 5) return suit;
  if (suit) return f == 2 && (s & 1) == 1;
  int v = f == 1 ? personBits(code, 6, 7) : f == 2 ? personBits(code, 12, 3) : f == 3 ? personBits(code, 14, 3) : personBits(code, 16, 3);
  return ((s >> v) & 1) == 1;
}

// `pose`: 0 walking, -1 standing, 0..1 sitting down, below -2 a stride of its own: reach -pose - 2 at `phase`
vec3 personPose(vec3 p, inout vec3 n, float flag, float code, float pose, float phase, float time) {
  float z0 = abs(p.z);
  if (p.y < 1.43) p.xz *= 0.90 + 0.09 * float(personBits(code, 19, 3));
  if (flag > -20.5) return p;
  bool arm = flag > -22.5;
  // At the wheel of a car; 9 beside or behind it, hands in the lap; 10 at that of a lorry
  if (pose > 6.9) pose = pose > 9.5 != arm && pose > 8.5 ? 2.0 : clamp(pose - 7.0, 0.0, 1.0);
  float sgn = (flag > -21.5 || (flag < -23.5)) ? -1.0 : 1.0;
  if (pose > 1.5) {
    // Seated: 2 hands in the lap, 3 typing, 4 eating. On their feet: 5 hands at work, 6 taking things off a shelf
    int does = int(pose + 0.5);
    if (does > 4 && !arm) return p;
    bool low = arm ? p.y < 1.0 || (p.y < 1.105 && z0 < 0.056) : p.y < 0.2 || (p.y < 0.425 && z0 < 0.08);
    vec2 top = arm ? vec2(1.34, 0.0) : vec2(0.78, 0.0);
    float a = arm ? -0.25 : -1.5708, joint = arm ? 1.10 : 0.42;
    float fore = -1.0;
    if (arm && does > 2) {
      float t = time + phase * 9.0;
      if (does == 3) {
        a = -0.42;
        fore = -1.50 + 0.05 * sin(t * 13.0 + sgn * 1.7) * step(0.0, sin(t * 0.9));
      } else if (does == 4) {
        float bite = sgn > 0.0 ? smoothstep(0.2, 0.9, sin(t * 1.1)) : 0.0;
        a = -0.45 - 0.35 * bite;
        fore = -1.35 - 0.95 * bite;
      } else if (does == 5) {
        a = -0.40 + 0.10 * sin(t * 1.7 + sgn);
        fore = -1.30 + 0.22 * sin(t * 2.6 + sgn * 1.3);
      } else {
        float take = sgn > 0.0 ? smoothstep(-0.3, 0.7, sin(t * 0.8)) : 0.0;
        a = -0.15 - 1.15 * take;
        fore = (sgn > 0.0 ? -0.35 : -1.35) - 1.20 * take;
      }
    }
    if (low) {
      top += vec2(cos(a), sin(a)) * (joint - top.x);
      a = arm ? fore : 0.0;
    }
    float c = cos(a), s = sin(a), d = p.y - (low ? joint : top.x);
    // Down to the floor
    if (low && !arm) d *= 1.22;
    n = vec3(n.x, n.y * c - n.z * s, n.y * s + n.z * c);
    return vec3(p.x, top.x + d * c - p.z * s, top.y + d * s + p.z * c);
  }
  float sit = clamp(pose, 0.0, 1.0);
  float ang = pose < -1.5 ? sin(phase) * (-pose - 2.0) : pose < -0.5 ? 0.0 : sin(time * 7.2 + phase) * 0.46 * (1.0 - sit);
  ang = ang * sgn * (arm ? 0.8 : 1.0) - (arm ? 0.75 : 1.38) * sit;
  float py = arm ? 1.34 : 0.78;
  float ca = cos(ang), sa = sin(ang), dy = p.y - py;
  n = vec3(n.x, n.y * ca - n.z * sa, n.y * sa + n.z * ca);
  return vec3(p.x, py + dy * ca - p.z * sa, dy * sa + p.z * ca);
}

vec3 personColour(vec3 enc, float code, vec3 top) {
  const vec3 SKINS[6] = vec3[6](vec3(0.90, 0.72, 0.60), vec3(0.85, 0.65, 0.51), vec3(0.74, 0.53, 0.38), vec3(0.56, 0.37, 0.25), vec3(0.38, 0.24, 0.16), vec3(0.25, 0.16, 0.11));
  const vec3 HAIRS[8] = vec3[8](vec3(0.045, 0.04, 0.045), vec3(0.12, 0.075, 0.05), vec3(0.26, 0.15, 0.08), vec3(0.68, 0.50, 0.24), vec3(0.46, 0.15, 0.06), vec3(0.42, 0.42, 0.43), vec3(0.78, 0.78, 0.77), vec3(0.72, 0.20, 0.50));
  const vec3 LEGS[8] = vec3[8](vec3(0.08, 0.11, 0.22), vec3(0.05, 0.05, 0.065), vec3(0.17, 0.29, 0.50), vec3(0.32, 0.33, 0.36), vec3(0.55, 0.45, 0.29), vec3(0.28, 0.18, 0.11), vec3(0.80, 0.79, 0.75), vec3(0.38, 0.09, 0.14));
  const vec3 EXTRA[8] = vec3[8](vec3(0.30, 0.17, 0.09), vec3(0.09, 0.10, 0.12), vec3(0.62, 0.12, 0.12), vec3(0.12, 0.27, 0.52), vec3(0.72, 0.58, 0.36), vec3(0.13, 0.36, 0.23), vec3(0.76, 0.74, 0.69), vec3(0.85, 0.52, 0.10));
  int m = int(enc.b + 0.5);
  bool bare = (m == 7 && personBits(code, 12, 3) != 0) || (m == 8 && personBits(code, 18, 1) == 1);
  vec3 bottom = LEGS[personBits(code, 9, 7)];
  vec3 c = (m == 0 || bare) ? SKINS[min(personBits(code, 0, 7), 5)]
    : m == 1 ? HAIRS[personBits(code, 3, 7)]
    : (m == 2 || m == 8) ? top
    : (m == 3 || m == 7) ? bottom
    : m == 4 ? vec3(0.09, 0.075, 0.07)
    : m == 5 ? EXTRA[(personBits(code, 9, 7) * 3 + personBits(code, 3, 7) + personBits(code, 0, 7)) & 7]
    : vec3(0.03);
  if (personBits(code, 22, 1) == 1) c = m == 6 ? vec3(0.10, 0.075, 0.03) : m == 5 ? mix(EXTRA[personBits(code, 9, 7)], vec3(0.95, 0.42, 0.08), 0.5) : m == 4 ? vec3(0.30, 0.31, 0.34) : vec3(0.80, 0.81, 0.83);
  return c * enc.r;
}
"#;

/// Moving parts of the player's vehicles, and how they fold up to become another one.
const CRAFT_GLSL: &str = r#"
// Turn in the plane of up and ahead around a hinge
void nod(inout vec3 p, inout vec3 n, vec2 hinge, float a) {
  float c = cos(a), s = sin(a);
  vec2 r = p.yz - hinge;
  p.yz = hinge + vec2(r.x * c + r.y * s, r.y * c - r.x * s);
  n.yz = vec2(n.y * c + n.z * s, n.z * c - n.y * s);
}

// Hub of a wheel of the car, or of the rover if there is something behind the point of its flag
vec3 wheelHub(float flag) {
  float k = fract(-flag), side = (flag < -4.5 && flag > -5.5) || flag < -6.5 ? 1.0 : -1.0;
  if (k < 0.1) return vec3(1.02 * side, 0.38, flag > -5.5 ? 1.38 : -1.38);
  return vec3(1.30 * side, 0.50, flag > -5.5 ? 1.75 : k < 0.32 ? -2.80 : -1.72);
}

// How far it turns with the steering: the last wheels of the rover help
float wheelTurn(float flag) {
  return flag > -5.5 ? 1.0 : fract(-flag) > 0.1 && fract(-flag) < 0.32 ? -0.6 : 0.0;
}

// `pack` holds how far the door is open (0..100) + 128 times the legs (0..100), and turns of the propeller behind the
// point; for the car the door comes on top of its wheels
void craftPart(inout vec3 p, inout vec3 n, float flag, float pack) {
  float door = mod(floor(pack), 128.0) * 0.01, legs = min(floor(pack / 128.0) * 0.01, 1.0);
  if (flag > -13.5) {
    float a = fract(pack) * 6.2831853, c = cos(a), s = sin(a);
    p.xy = vec2(p.x * c - p.y * s, p.x * s + p.y * c);
    n.xy = vec2(n.x * c - n.y * s, n.x * s + n.y * c);
  } else if (flag > -14.5) {
    p.y = mix(-0.30 + (p.y + 0.4) * 0.05, p.y, legs);
    p.xz *= mix(0.9, 1.0, legs);
  } else if (flag > -15.5) nod(p, n, vec2(-0.62, -1.80), mix(-0.125, 0.555, door));
  else if (flag > -16.5) {
    float a = floor(pack / 4096.0) / 15.0 * 1.15, c = cos(a), s = sin(a);
    vec2 r = p.xz - vec2(0.93, 0.62);
    p.xz = vec2(0.93, 0.62) + vec2(r.x * c - r.y * s, r.y * c + r.x * s);
    n.xz = vec2(n.x * c - n.z * s, n.z * c + n.x * s);
  } else if (flag > -17.5) nod(p, n, vec2(0.69, 0.30), door * 0.95);
  else if (flag > -18.5) p.x += door * 0.93;
  else nod(p, n, vec2(3.42, 1.25), door * -1.9);
}

// Saloons and estate cars share a mesh: which parts this one has follows from its paint
// Cars of a train have a code: which of their ends are joined to another, and whether they bear the pantograph
bool carPart(float flag, vec3 paint, float pack, float z) {
  if (flag > 29.5 && flag < 30.07) return (fract(sin(dot(paint, vec3(127.1, 311.7, 74.7))) * 4375.85) > 0.56) == (flag > 30.03);
  if (flag < -1.5 || flag > 2.5) return true;
  float k = flag - floor(flag + 0.5);
  if (pack < -7.5) {
    float code = floor(0.5 - pack) - 8.0;
    // Goods trains: locomotive, boxes, tank, coal, timber
    float load = floor(code * 0.125);
    if (load > 0.5) return abs(k - (load < 1.5 ? 0.22 : load < 2.5 ? 0.42 : load < 3.5 ? 0.32 : load < 4.5 ? -0.42 : 0.12)) < 0.02 || load > 1.5 && abs(k + 0.32) < 0.02;
    if (abs(k + 0.2) < 0.02) return code > 3.5;
    bool joined = mod(floor(code / (z > 0.0 ? 1.0 : 2.0)), 2.0) > 0.5;
    return abs(k - 0.1) < 0.02 ? !joined : abs(k + 0.1) < 0.02 ? joined : true;
  }
  bool estate = fract(sin(dot(paint, vec3(127.1, 311.7, 74.7))) * 4375.85) > 0.56;
  return abs(k - 0.2) < 0.02 ? !estate : abs(k - 0.4) < 0.02 ? estate : true;
}

// Wheels of the traffic (`wheel.rs`), at the same places as there; `pack` below zero holds where they point and how far they have turned
void roadWheel(inout vec3 p, inout vec3 n, float flag, float pack) {
  if (pack > -0.5) return;
  int at = int((flag - 30.0) * 50.0 + 0.5);
  vec2 hub = at < 4 ? vec2(0.34, at % 2 == 0 ? 1.32 : -1.32) : at < 6 ? vec2(0.46, at == 4 ? 1.72 : -2.85) : vec2(0.47, at == 6 ? 2.75 : at == 7 ? -1.85 : -3.05);
  float a = fract(-pack) * 6.2831853, s = sin(a), c = cos(a);
  vec2 q = p.yz - hub;
  p.yz = vec2(q.x * c - q.y * s, q.x * s + q.y * c);
  n.yz = vec2(n.y * c - n.z * s, n.y * s + n.z * c);
  if (at % 2 == 0) {
    float way = (floor(-pack) - 32.0) / 31.0 * 0.6, x = p.x > 0.0 ? 0.77 : -0.77;
    s = sin(way);
    c = cos(way);
    float dx = p.x - x;
    p = vec3(x + dx * c + p.z * s, p.y, p.z * c - dx * s);
    n = vec3(n.x * c + n.z * s, n.y, n.z * c - n.x * s);
  }
  p.yz += hub;
}

// `code` = 10 x number of the vehicle (1 car .. 5 spaceship) + how far it is unfolded. At 0 all of them are the same
// compact body; from there first the length grows, then the height, then everything that sticks out.
float craftFold(inout vec3 p, vec3 n, float code) {
  const vec4 SIZE[5] = vec4[5](vec4(1.10, 0.80, 2.35, 0.82), vec4(6.2, 1.2, 5.8, 0.10), vec4(2.3, 2.6, 8.4, 1.6), vec4(2.4, 2.4, 8.6, 0.3), vec4(5.2, 1.9, 7.2, 0.3));
  const vec3 CORE = vec3(1.3, 0.85, 3.3);
  int k = clamp(int(code * 0.1) - 1, 0, 4);
  float m = fract(code * 0.1) * 10.0;
  m = clamp(m, 0.0, 1.0);
  vec4 z = SIZE[k];
  float mid = k == 0 ? 0.82 : 0.0;
  vec3 far = min(abs(p - vec3(0.0, z.w, 0.0)) / z.xyz, 1.0);
  float grow = smoothstep(0.0, 0.62, m);
  float tall = smoothstep(0.12 + 0.22 * far.z, 0.62 + 0.22 * far.z, m);
  float wide = smoothstep(0.18 + 0.30 * far.x, 0.66 + 0.32 * far.x, m);
  vec3 q = p;
  q.z *= mix(min(CORE.z / z.z, 1.0), 1.0, grow);
  q.x *= mix(min(CORE.x / z.x, 1.0), 1.0, wide);
  q.y = mix(mid + (p.y - z.w) * min(CORE.y / z.y, 1.0), p.y, tall);
  // The panels come apart meanwhile
  float busy = sin(m * 3.1415926);
  float which = fract(sin(dot(floor(p * 0.9) + n * 3.0, vec3(12.99, 78.23, 37.72))) * 43758.5);
  p = q + n * busy * 0.16 * which;
  return busy;
}
"#;

/// Instanced Living-City & 3rd-Person Voxel Actor Vertex Shader (Cars, Buses, Trucks, Trains, Pedestrians, Player Buggy & Airplane).
pub fn actor_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec4 aColFlag;\n\
         layout(location = 3) in vec4 iPosScale;\n\
         layout(location = 4) in vec4 iFwdPhase;\n\
         layout(location = 5) in vec4 iUpPad;\n\
         layout(location = 6) in vec4 iTintPad;\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vLocal;\nflat out vec3 vEye;\nout vec4 vColFlag;\nout float vPhase;\nout float vMorphGlow;\nout vec3 vSunLit;\nout vec3 vAmbSky;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{PERSON_GLSL}\n{CRAFT_GLSL}\n{OVER_GROUND_GLSL}\n{}",
        r#"
void main() {
  vec3 fwd = normalize(iFwdPhase.xyz);
  vec3 up0 = normalize(iUpPad.xyz);
  vec3 right = normalize(cross(fwd, up0));
  vec3 trueUp = normalize(cross(right, fwd));

  vec3 lp = aPos;
  vec3 ln = aNormal;
  float flag = aColFlag.a;
  bool person = flag < -19.5;
  if (person && !personPart(aColFlag.g, iUpPad.w) || !carPart(flag, iTintPad.rgb, iUpPad.w, aPos.z)) {
    gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    return;
  }

  // Smooth GPU-animated bi-parting train/bus sliding doors (`flag = -11 / -12`),
  // hinged swinging car doors (`flag = -10`), Boids bird wings (`flag = -8 / -9`),
  // PlayerBuggy spinning/steering wheels (`flag = -4..-7`), and walking/sitting citizens (`flag = -2 / -3`)!
  if (person) {
    lp = personPose(lp, ln, flag, iUpPad.w, iTintPad.w, iFwdPhase.w, uPlanetUpTime.w);
  } else if (flag > 29.5) {
    roadWheel(lp, ln, flag, iTintPad.w);
  } else if (flag < -12.5) {
    craftPart(lp, ln, flag, iTintPad.w);
  } else if (flag < -10.5) {
    float doorOpen = clamp(iTintPad.w, 0.0, 1.0);
    float slideDir = (flag < -11.5) ? 1.0 : -1.0;
    lp.z += slideDir * doorOpen * 0.68;
  } else if (flag < -9.5) {
    float doorOpen = clamp(iTintPad.w, 0.0, 1.0);
    vec3 hinge = vec3(0.90, 0.72, 0.62);
    vec3 rel = lp - hinge;
    float ang = doorOpen * 1.18;
    float ca = cos(ang), sa = sin(ang);
    rel = vec3(rel.x * ca - rel.z * sa, rel.y, rel.x * sa + rel.z * ca);
    ln = vec3(ln.x * ca - ln.z * sa, ln.y, ln.x * sa + ln.z * ca);
    lp = hinge + rel;
  } else if (flag < -7.5) {
    float side = (flag < -8.5) ? 1.0 : -1.0;
    vec3 pivot = vec3(side * 0.16, 0.10, 0.05);
    vec3 rel = lp - pivot;
    float flap = sin(iFwdPhase.w) * 0.64 * side;
    float cf = cos(flap), sf = sin(flap);
    rel = vec3(rel.x * cf - rel.y * sf, rel.x * sf + rel.y * cf, rel.z);
    ln = vec3(ln.x * cf - ln.y * sf, ln.x * sf + ln.y * cf, ln.z);
    lp = pivot + rel;
  } else if (flag < -3.5) {
    vec3 hub = wheelHub(flag);
    vec3 rel = lp - hub;
    float wheelPack = iTintPad.w;
    float spinAng = fract(wheelPack) * 6.2831853;
    float cs = cos(spinAng), sn = sin(spinAng);
    // 1. Spin wheel smoothly around local axle (+X) so top rolls forward (+Z)!
    rel = vec3(rel.x, rel.y * cs - rel.z * sn, rel.y * sn + rel.z * cs);
    ln = vec3(ln.x, ln.y * cs - ln.z * sn, ln.y * sn + ln.z * cs);
    // 2. Steer Front-Left (-4) & Front-Right (-5) wheels around kingpin (+Y) matching steering angle!
    if (wheelTurn(flag) != 0.0) {
      float steerNorm = mod(floor(wheelPack), 4096.0) / 4095.0;
      float steerAng = (steerNorm * 2.0 - 1.0) * 0.70 * wheelTurn(flag);
      float cy = cos(steerAng), sy = sin(steerAng);
      rel = vec3(rel.x * cy + rel.z * sy, rel.y, -rel.x * sy + rel.z * cy);
      ln = vec3(ln.x * cy + ln.z * sy, ln.y, -ln.x * sy + ln.z * cy);
    }
    lp = hub + rel;
  }

  // Smooth GPU-animated 3D Buggy <-> Airplane mechanical transformation (`iUpPad.w`)!
  float morph = flag < -19.5 || iUpPad.w < -7.5 ? 0.0 : iUpPad.w;
  float morphGlow = 0.0;
  if (morph > 9.5) {
    morphGlow = craftFold(lp, ln, morph);
  } else if (morph > 0.001) {
    // PlayerAirplane unfolding from Buggy hull (`m = 0 -> folded`, `m = 1 -> full swept jet`)
    float m = clamp(morph, 0.0, 1.0);
    float wOpen = smoothstep(0.14, 0.94, m);
    float tOpen = smoothstep(0.22, 0.98, m);
    float fOpen = smoothstep(0.0, 0.72, m);
    if (abs(lp.x) > 0.82 && lp.z > -3.5) {
      // Swept main wings & engine nacelles unfold outward from fuselage sides!
      float sx = sign(lp.x);
      float spanOut = abs(lp.x) - 0.80;
      lp.x = sx * (0.76 + spanOut * wOpen);
      lp.z -= (1.0 - wOpen) * spanOut * 0.28;
      lp.y -= (1.0 - wOpen) * 0.14;
    } else if (lp.z < -3.5) {
      // Horizontal tailplane & vertical tailfin deploy from rear fuselage!
      lp.x *= mix(0.22, 1.0, tOpen);
      if (lp.y > 0.45) {
        lp.y = mix(0.32, lp.y, tOpen);
      }
    }
    lp.z *= mix(0.42, 1.0, fOpen);
    lp.xy *= mix(0.68, 1.0, fOpen);
    morphGlow = sin(m * 3.1415926);
  } else if (morph < -0.001) {
    // PlayerBuggy retracting wheels & spoiler into Jet fuselage (`m = 0 -> full car`, `m = 1 -> stowed`)
    float m = clamp(-morph, 0.0, 1.0);
    float wRetract = smoothstep(0.0, 0.62, m);
    float sRetract = smoothstep(0.05, 0.55, m);
    float cShrink = smoothstep(0.24, 1.0, m);
    if (lp.y < 0.78 && abs(lp.x) > 0.78) {
      // Retract all 4 chunky rally wheels inward & upward into the hull!
      lp.x *= mix(1.0, 0.42, wRetract);
      lp.y += wRetract * 0.50;
    } else if (lp.z < -1.75 && lp.y > 0.96) {
      // Fold GT rear spoiler flush into rear deck
      lp.y = mix(lp.y, 0.96, sRetract);
    }
    lp.xy = vec2(lp.x * mix(1.0, 0.44, cShrink), 0.78 + (lp.y - 0.78) * mix(1.0, 0.46, cShrink));
    lp.z *= mix(1.0, 0.62, cShrink);
    morphGlow = sin(m * 3.1415926);
  }

  float sc = iPosScale.w;
  vec3 wPos = iPosScale.xyz + (right * lp.x + trueUp * lp.y + fwd * lp.z) * sc;
  vec3 wNorm = normalize(right * ln.x + trueUp * ln.y + fwd * ln.z);

  vec3 col = aColFlag.rgb;
  if (person) {
    col = personColour(aColFlag.rgb, iUpPad.w, iTintPad.rgb);
  } else if (flag < -0.5 && flag > -1.5 || flag < -15.5 && flag > -16.5 && col.r > 0.99) {
    col *= iTintPad.rgb; // painted car/bus/truck/train/jacket/animal/hull body!
  } else if (flag < -7.5 && flag > -9.5 && abs(aPos.x) < 0.85) {
    col *= iTintPad.rgb; // bird inner-wing plumage tint (dark wingtips stay crisp)!
  } else if (flag < -9.5 && flag > -10.5 && aPos.y < 0.96) {
    col *= iTintPad.rgb; // hinged car door lower painted panel!
  } else if (flag < -10.5 && flag > -12.5 && aPos.y >= 1.24 && aPos.y <= 1.74) {
    col *= iTintPad.rgb; // sliding train/bus door livery stripe!
  }

  vec3 up = uPlanetUpTime.xyz;
  vec3 sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm);

  vWorld = wPos;
  vNormal = wNorm;
  vLocal = lp;
  vec3 eye = (uCamPosAlt.xyz - iPosScale.xyz) / sc;
  vEye = vec3(dot(eye, right), dot(eye, trueUp), dot(eye, fwd));
  vColFlag = vec4(col, flag);
  vPhase = iFwdPhase.w;
  vMorphGlow = morphGlow;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.52, vec3(0.003, 0.005, 0.012)) * (0.08 + 0.92 * dayAmt) + nightLight(normalize(vNormal), dayAmt);
  // Out in space and on the Moon no air of the Earth reddens or dims the sun; dust and hulls around throw some light back
  if (camAltKm > 120.0) {
    float space = smoothstep(120.0, 240.0, camAltKm);
    float high = smoothstep(-0.05, 0.30, dot(up0, sunDir));
    vSunLit = mix(vSunLit, vec3(1.72, 1.69, 1.62), space);
    vAmbSky = mix(vAmbSky, vec3(0.045, 0.048, 0.058) + vec3(0.36, 0.355, 0.35) * high * (0.62 - 0.38 * dot(wNorm, up0)), space);
  }
  // In a lit room, brighter from above
  if (person && personBits(iUpPad.w, 21, 1) == 1) vAmbSky = vAmbSky * 0.45 + vec3(0.36, 0.315, 0.255) * (0.80 + 0.30 * dot(wNorm, up0));
  // A ship under the lamps of its berth
  if (!person && iUpPad.w < -7.5 && camAltKm > 120.0) vAmbSky += vec3(0.30, 0.31, 0.34) * (0.72 + 0.28 * dot(wNorm, up0));
  gl_Position = uViewProj * vec4(overCoarseGround(wPos), 1.0);
}
"#
    )
}

/// Instanced Living-City & 3rd-Person Voxel Actor Fragment Shader (PBR + Headlights + Brake Lights + Jet Exhaust).
pub fn actor_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vLocal;\nflat in vec3 vEye;\nin vec4 vColFlag;\nin float vPhase;\nin float vMorphGlow;\nin vec3 vSunLit;\nin vec3 vAmbSky;\n\
         out vec4 fragColor;\n{MATERIAL_GLSL}\n{}\n{}\n{}\n{}",
        town_shaders::either(town_shaders::PATTERN_GLSL, ""),
        town_shaders::either(town_shaders::SEATS_GLSL, ""),
        town_shaders::either(town_shaders::BOUNCE_GLSL, ""),
        r#"
void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 sunDir = uSunDirInt.xyz;
  float sunH = dot(uPlanetUpTime.xyz, sunDir);
  float night = uCamPosAlt.w > 200.0 ? 0.35 : smoothstep(0.18, -0.06, sunH);

  vec3 albedo = vColFlag.rgb;
  float flag = vColFlag.a;
  vec3 emissive = vec3(0.0);
  float specStr = (flag < -0.5 && flag > -1.5) ? 0.42 : 0.20;
  float specPow = (flag < -0.5 && flag > -1.5) ? 46.0 : 24.0;

  if (flag > 29.5) {
    // Rubber and rims
    specStr = 0.10 + 0.5 * smoothstep(0.3, 0.6, albedo.g);
  } else if (flag > 2.5) {
    // Jet engine afterburner / exhaust glow (boosts strongly with throttle/afterburner in `vPhase`!)
    float pulse = 0.86 + 0.14 * sin(uPlanetUpTime.w * 28.0);
    emissive = albedo * (1.2 + 4.8 * clamp(vPhase, 0.2, 1.6)) * pulse;
  } else if (flag > 1.5) {
    // Red taillights / brake lights (glows bright on braking or at night!)
    emissive = albedo * (0.45 + 3.8 * night + 4.5 * clamp(vPhase, 0.0, 1.0));
  } else if (flag > 0.5) {
    // Headlights / train passenger windows / aircraft cockpit & wingtip nav lights!
    emissive = albedo * (0.55 + 5.8 * night);
  }
  // Sleek cyan-energy rim pulse during 0.85s mechanical Buggy <-> Airplane transformation!
  if (vMorphGlow > 0.01) {
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.2);
    emissive += vec3(0.24, 0.78, 1.0) * vMorphGlow * (0.14 + 1.15 * rim);
  }

/*PAINT*/
  float ndl = max(dot(N, sunDir), 0.0);
  float camDist = distance(uCamPosAlt.xyz, vWorld);
  float sunVis = (ndl > 0.001 && camDist < 900.0) ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), specPow) * specStr * ndl * sunVis;
  vec3 cityDirect = (night > 0.005 && camDist < 320.0) ? evalCityLights(vWorld, N, V, 0.42, albedo) : vec3(0.0);
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky) + vSunLit * spec + cityDirect + emissive;
/*SHINE*/
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
        .replace("/*PAINT*/", town_shaders::either(town_shaders::PAINT_GLSL, ""))
        .replace("/*SHINE*/", town_shaders::either("  if (uCamPosAlt.w < 100.0) col += albedo * offTheStreet(N, upA, sunDir, vSunLit) + mirror + vSunLit * (hotA * sunVis - spec);", ""))
    )
}

/// Clear panes of buses and trains, over what is behind them.
pub fn vehicle_glass_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nout vec4 fragColor;\n{}\n{}\n{}",
        town_shaders::PATTERN_GLSL,
        town_shaders::BOUNCE_GLSL,
        r#"
void main() {
  vec3 N = normalize(vNormal), V = normalize(uCamPosAlt.xyz - vWorld), sunDir = uSunDirInt.xyz;
  float F = 0.05 + 0.90 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  float sunVis = dot(N, sunDir) > 0.001 ? sampleSunShadow(vWorld, N, sunDir) : 0.0;
  vec3 col = aroundTown(reflect(-V, N), uPlanetUpTime.xyz, sunDir, vAmbSky, vSunLit, 0.04, 1.0) * F + vSunLit * gleam(N, V, sunDir, 0.08, 0.05) * sunVis;
  fragColor = vec4(max(col, vec3(0.0)), min(F + 0.13, 1.0));
}
"#
    )
}

/// Volumetric Instanced Tire Dust & Drift Smoke Billboard Vertex Shader!
pub fn dust_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec2 aCorner;\n\
         layout(location = 1) in vec4 iPosSize;\n\
         layout(location = 2) in vec4 iColAlpha;\n\
         layout(location = 3) in vec4 iRotLifeSeed;\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec2 vUv;\nout vec3 vWorld;\nout vec4 vColAlpha;\nout vec3 vLifeSeedSmoke;\nout vec3 vSunLit;\nout vec3 vAmbSky;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  float sz = iPosSize.w;
  float rot = iRotLifeSeed.x;
  float cr = cos(rot), sr = sin(rot);
  vec2 rc = vec2(aCorner.x * cr - aCorner.y * sr, aCorner.x * sr + aCorner.y * cr);

  vec3 camRight = uCamRightAspect.xyz;
  vec3 camUp = uCamUpPad.xyz;
  vec3 up = uPlanetUpTime.xyz;
  // Lift puff center gently above tire patch as it expands so it billows naturally above ground!
  vec3 center = iPosSize.xyz + up * (sz * 0.34);
  vec3 wPos = center + (camRight * rc.x + camUp * rc.y) * (sz * 0.55);

  vec3 sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (center - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm);

  vUv = aCorner;
  vWorld = wPos;
  vColAlpha = iColAlpha;
  vLifeSeedSmoke = iRotLifeSeed.yzw;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.58, vec3(0.003, 0.005, 0.012)) * (0.08 + 0.92 * dayAmt) + nightLight(uPlanetUpTime.xyz, dayAmt);
  if (camAltKm > 200.0) {
    vSunLit = vec3(1.44, 1.42, 1.38);
    vAmbSky = vec3(0.20, 0.20, 0.205);
  }
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// Volumetric Instanced Tire Dust & Drift Smoke Fragment Shader:
/// Procedural 3-octave billowing turbulence + hemisphere 3D puff self-shading + CSM shadows + backlit Mie glow!
pub fn dust_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         in vec2 vUv;\nin vec3 vWorld;\nin vec4 vColAlpha;\nin vec3 vLifeSeedSmoke;\nin vec3 vSunLit;\nin vec3 vAmbSky;\n\
         out vec4 fragColor;\n{}",
        r#"
float dHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float dNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(dHash(i), dHash(i + vec2(1.0, 0.0)), u.x),
    mix(dHash(i + vec2(0.0, 1.0)), dHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float dFbm(vec2 p) {
  float v = 0.0;
  v += 0.54 * dNoise(p);
  v += 0.30 * dNoise(p * 2.05 + vec2(11.3, 4.7));
  v += 0.16 * dNoise(p * 4.20 + vec2(3.1, 19.8));
  return v;
}

void main() {
  float r2 = dot(vUv, vUv);
  if (r2 >= 1.0) discard;
  float r = sqrt(r2);

  float life = vLifeSeedSmoke.x;
  float seed = vLifeSeedSmoke.y;
  float isSmoke = vLifeSeedSmoke.z;

  // Organic swirling billowing cloud mask that curls & erodes cleanly from edges over lifetime!
  vec2 q = vUv * mix(2.2, 3.1, life) + vec2(seed, seed * 0.71) + vec2(0.0, -life * 0.85);
  float n = dFbm(q);
  float radial = smoothstep(1.0, 0.16, r);
  float erode = mix(0.20, 0.56, life);
  float billow = smoothstep(erode, erode + 0.52, radial * (0.62 + 0.76 * n));
  float alpha = billow * vColAlpha.a;
  if (alpha <= 0.008) discard;

  // Pseudo-3D spherical puff normal for volumetric top/bottom & side sunlight shading!
  float nz = sqrt(max(0.0, 1.0 - r2));
  vec3 N = normalize(
    uCamRightAspect.xyz * (vUv.x * 0.75 + (n - 0.5) * 0.35)
    + uCamUpPad.xyz * (vUv.y * 0.75 + (n - 0.5) * 0.35)
    - uCamFwdFov.xyz * nz
  );

  vec3 sunDir = uSunDirInt.xyz;
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  float sunVis = sampleSunShadow(vWorld, uPlanetUpTime.xyz, sunDir);
  // Wrap diffuse + Mie forward-scattering warm backlit halo!
  float wrapNdl = clamp(dot(N, sunDir) * 0.52 + 0.48, 0.0, 1.0);
  float fwdScatter = pow(max(dot(-V, sunDir), 0.0), 3.5) * (0.55 + 0.35 * isSmoke);
  vec3 lit = vSunLit * sunVis * (wrapNdl * 0.92 + fwdScatter * (1.0 - alpha * 0.45)) + vAmbSky * 1.15;

  vec3 col = vColAlpha.rgb * lit;
  fragColor = vec4(max(col, vec3(0.0)), alpha);
}
"#
    )
}

/// 1-Draw-Call Batched 3D Streetscape Props Vertex Shader (10-float stride: pos3 + norm3 + colEmis4).
/// Puts one piece of street furniture in its place, see `seamoon_core::furniture`. Red below zero stands for the
/// colour of the instance.
const ITEM_PLACE_GLSL: &str = r#"
layout(location = 3) in vec4 iPosSize;
layout(location = 4) in vec4 iFwdCode;
vec3 place(out vec3 n, out vec4 c) {
  vec3 up = uPlanetUpTime.xyz;
  vec3 right = normalize(cross(iFwdCode.xyz, up));
  n = right * aNormal.x + up * aNormal.y + normalize(iFwdCode.xyz) * aNormal.z;
  c = aColEmis;
  if (c.r < 0.0) {
    float k = mod(iFwdCode.w, 32768.0);
    c.rgb = -c.r * vec3(floor(k / 1024.0), floor(mod(k, 1024.0) / 32.0), mod(k, 32.0)) / 31.0;
  }
  return iPosSize.xyz + (right * aPos.x + up * aPos.y) * iPosSize.w + iFwdCode.xyz * aPos.z;
}
"#;

/// Light that is left under water, and the lamp a diver carries where the sun does not reach.
pub const DEEP_GLSL: &str = r#"
// What is left of the light from `down` metres under the surface for an eye above it: red goes first
vec3 seaThrough(float down) {
  return uFlags.z > 0.01 || down <= 0.0 ? vec3(1.0) : exp(-down * vec3(0.60, 0.15, 0.115));
}
// Light that the waves gather on the bottom of clear shallows
float shallowNet(vec3 p, float t, float down) {
  float a = 0.0;
  vec3 q = p * 2.6;
  for (int i = 0; i < 2; i++) {
    float f = float(i) * 1.7 + 1.0;
    q += vec3(sin(q.z * 0.9 + t * 1.1 * f), sin(q.x * 0.8 - t * 0.7), sin(q.y * 0.9 + q.x * 0.6 - t * 0.9 * f)) * 0.8;
    a += abs(sin(q.x + q.y * 0.6) + sin(q.z * 1.1 - q.y * 0.5)) * 0.5;
    q = q.yzx * 1.37 + 3.1;
  }
  return pow(max(1.0 - a * 0.62, 0.0), 3.0) * smoothstep(0.03, 0.5, down) * exp(-down / 7.0) * 2.2;
}
vec3 seaDim(vec3 p) {
  float down = -(uCamPosAlt.w * 1000.0 + dot(p - uCamPosAlt.xyz, uPlanetUpTime.xyz));
  return down > 0.0 ? exp(-down * vec3(0.040, 0.013, 0.0085)) : vec3(1.0);
}
vec3 diverLamp(vec3 p, vec3 n) {
  float on = smoothstep(45.0, 140.0, uFlags.z);
  if (on < 0.01) return vec3(0.0);
  vec3 to = uCamPosAlt.xyz - p;
  float d = max(length(to), 0.3);
  to /= d;
  float cone = smoothstep(0.62, 0.90, dot(-to, uCamFwdFov.xyz));
  return vec3(1.0, 0.95, 0.84) * (on * (0.10 + 0.90 * cone) * (0.25 + 0.75 * max(dot(n, to), 0.0)) * 2.6 / (1.0 + d * d / 90.0));
}
float caustics(vec3 p, float t) {
  float a = sin(p.x * 0.9 + sin(p.z * 0.7 + t) * 1.4 + t * 1.3) + sin(p.z * 1.1 + sin(p.x * 0.8 - t * 0.8) * 1.4 - t) + sin((p.x + p.y - p.z) * 0.7 + t * 0.9);
  return pow(max(0.0, 1.0 - abs(a) * 0.55), 3.0);
}
"#;

/// Wild plants, rocks and animals (`wild_mesh`). `aColMove.a` is how a vertex moves, or light of its own.
const WILD_PLACE_GLSL: &str = r#"
layout(location = 3) in vec4 iPosSize;
layout(location = 4) in vec4 iFwdCode;
layout(location = 5) in vec4 iUpPhase;
vec3 wildMove(vec3 p, inout vec3 n, float code, float act, float phase, float t) {
  if (code >= 0.0) return p;
  float c = -code;
  if (c < 2.0) {
    float w = c - 1.0;
    float gust = 0.6 + 0.4 * sin(t * 0.53 + phase * 9.0);
    p.x += w * gust * (0.085 * sin(t * 1.7 + phase * 40.0) + 0.05);
    p.z += w * gust * 0.055 * sin(t * 2.3 + phase * 23.0 + p.x * 2.0);
  } else if (c < 4.0) {
    float w = c - 3.0;
    p.x += w * 0.17 * sin(t * 0.8 + phase * 6.0 - p.y * 2.2);
    p.z += w * 0.12 * sin(t * 0.63 + phase * 11.0 - p.y * 1.7);
  } else if (c < 50.0) {
    float leg = floor(c / 10.0), hip = c - leg * 10.0;
    float ph = phase + ((leg == 1.0 || leg == 4.0) ? 0.0 : 3.14159);
    float amp = act > 0.0 ? min(0.20 + act * 0.055, 0.85) : 0.0;
    float a = sin(ph) * amp;
    float y = p.y - hip;
    float low = clamp(-y / max(hip, 0.05), 0.0, 1.0);
    p.z += (-y) * sin(a);
    p.y = hip + y * cos(a) + low * max(cos(ph), 0.0) * amp * hip * 0.30;
  } else if (c < 60.0) {
    float hinge = c - 50.0, s = sign(p.x), r = abs(p.x) - hinge;
    float a = (0.12 + sin(phase + r * 1.2)) * (0.10 + 0.14 * act);
    p.x = s * (hinge + r * cos(a));
    p.y += r * sin(a);
    n = normalize(vec3(-s * sin(a), cos(a), 0.0) * (n.y < 0.0 ? -1.0 : 1.0));
  } else if (c < 80.0) {
    float back = clamp(0.5 - p.z, 0.0, 1.1);
    float off = sin(phase + p.z * 5.0) * (0.012 + 0.10 * back * back);
    if (c < 70.0) p.x += off; else p.y += off;
  } else if (c < 100.0) {
    float k = sin(phase);
    float low = clamp(1.0 - p.y, 0.0, 1.0);
    p.xz *= 1.0 + 0.20 * k * low;
    p.y += 0.06 * k;
    p.x += max(0.55 - p.y, 0.0) * 0.16 * sin(phase * 0.6 + p.y * 5.0);
  } else {
    c -= 1000.0;
    float y0 = floor(c) / 20.0, z0 = fract(c) * 4.0;
    float a = act > 0.0 ? 0.05 * sin(phase * 2.0) : 1.25 * smoothstep(-0.25, 0.35, sin(t * 0.21 + phase * 7.0)) + 0.04 * sin(t * 3.0);
    vec2 q = vec2(p.y - y0, p.z - z0);
    p.y = y0 + q.x * cos(a) - q.y * sin(a);
    p.z = z0 + q.x * sin(a) + q.y * cos(a);
    n.yz = vec2(n.y * cos(a) - n.z * sin(a), n.y * sin(a) + n.z * cos(a));
  }
  return p;
}
vec3 wildPlace(inout vec3 n, float code) {
  float act = floor(iFwdCode.w / 32768.0);
  vec3 p = wildMove(aPos, n, code, act, iUpPhase.w, uPlanetUpTime.w);
  vec3 right = normalize(cross(iFwdCode.xyz, iUpPhase.xyz));
  vec3 up = cross(right, iFwdCode.xyz);
  n = right * n.x + up * n.y + iFwdCode.xyz * n.z;
  return iPosSize.xyz + (right * p.x + up * p.y + iFwdCode.xyz * p.z) * iPosSize.w;
}
"#;

pub fn wild_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec4 aColMove;\n\
         {FRAME_UBO_GLSL}\n{WILD_PLACE_GLSL}\n{DEEP_GLSL}\n\
         uniform vec2 uReach;\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec4 vCol;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vFade;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 n = aNormal;
  vec3 wPos = wildPlace(n, aColMove.a);
  vec3 up = uPlanetUpTime.xyz;
  vec3 sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  vec3 dim = seaDim(wPos);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm);
  vSunLit = sampleTransmittance(uTransmittanceLut, max(rKm, ATMO_RE + 0.01), sunH) * uSunDirInt.w * 0.135 * cloudVis * dim;
  vAmbSky = (max(sampleMultiScatter(uMultiScatterLut, max(rKm, ATMO_RE + 0.01), sunH) * uSunDirInt.w * 0.50, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * dayAmt) + nightLight(uPlanetUpTime.xyz, dayAmt)) * dim;
  float k = mod(iFwdCode.w, 32768.0);
  vec3 hue = vec3(mod(k, 32.0), floor(mod(k, 1024.0) / 32.0), floor(k / 1024.0)) / 15.5;
  // What sways in the wind is leaf or stalk: 0.004 tells `wild_fs`
  vCol = vec4(aColMove.rgb * hue, aColMove.a < 0.0 && aColMove.a > -4.0 ? 0.004 : max(aColMove.a, 0.0));
  vWorld = wPos;
  vNormal = n;
  // Plants grow out of the ground at the end of their reach
  float dist = distance(uCamPosAlt.xyz, iPosSize.xyz);
  float reach = clamp(iPosSize.w * uReach.x, 22.0, iPosSize.w > 1.8 ? 1500.0 : 150.0) * uReach.y;
  vFade = uReach.x > 0.0 ? 1.0 - smoothstep(reach * 0.72, reach * 0.97, dist) : 1.0;
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// The sheet of a waterfall; `aFlow` = metres across, seconds fallen, share of the pool.
/// Bodies of rock and ice in space (`gpu_space`).
pub fn rock_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec3 aPos;\nlayout(location = 1) in vec3 aNormal;\nlayout(location = 2) in vec4 iPos;\nlayout(location = 3) in vec4 iTurn;\nlayout(location = 4) in vec4 iCol;\n\
         {FRAME_UBO_GLSL}\nout vec3 vWorld;\nout vec3 vNormal;\nout vec3 vObj;\nflat out vec4 vCol;\n{}",
        r#"
vec3 turned(vec3 p) {
  float c = cos(iTurn.w), s = sin(iTurn.w);
  return p * c + cross(iTurn.xyz, p) * s + iTurn.xyz * dot(iTurn.xyz, p) * (1.0 - c);
}
void main() {
  vWorld = iPos.xyz + turned(aPos) * iPos.w;
  vNormal = turned(aNormal);
  vObj = aPos * iPos.w;
  vCol = iCol;
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}
"#
    )
}

pub fn rock_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\nin vec3 vWorld;\nin vec3 vNormal;\nin vec3 vObj;\nflat in vec4 vCol;\nout vec4 fragColor;\n{}",
        r#"
float h31(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}
float vn(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h31(i), h31(i + vec3(1, 0, 0)), f.x), mix(h31(i + vec3(0, 1, 0)), h31(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(h31(i + vec3(0, 0, 1)), h31(i + vec3(1, 0, 1)), f.x), mix(h31(i + vec3(0, 1, 1)), h31(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
void main() {
  vec3 N = normalize(vNormal);
  float px = max(length(fwidth(vObj)), 1e-3);
  // Hills, boulders and gravel, each while it is larger than a pixel
  float height = 0.0, tone = 0.0, size = 520.0;
  for (int i = 0; i < 6; i++) {
    float w = 1.0 - smoothstep(0.12, 0.5, px / size);
    if (w > 0.0) {
      float n = vn(vObj / size + float(i) * 17.3) - 0.5;
      height += n * size * 0.16 * w;
      tone += n * w * (i < 2 ? 0.7 : 0.45);
    }
    size *= 0.30;
  }
  vec3 dx = dFdx(vWorld), dy = dFdy(vWorld);
  vec3 r1 = cross(dy, N), r2 = cross(N, dx);
  float det = dot(dx, r1);
  vec3 g = sign(det) * (dFdx(height) * r1 + dFdy(height) * r2);
  vec3 n = normalize(abs(det) * N - g + N * 1e-9);
  vec3 L = uSunDirInt.xyz, V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 albedo = vCol.rgb * (1.0 + 0.9 * tone);
  float gloss = max(vCol.a, 0.0);
  if (vCol.a < 0.0) {
    // A comet: bare ice where the dark crust is broken
    float ice = smoothstep(0.60, 0.85, vn(vObj / 260.0 + 5.0) * 0.55 + vn(vObj / 1900.0 + 9.0) * 0.55 + 0.5 * tone);
    albedo = mix(albedo, vec3(0.62, 0.70, 0.76), ice * 0.5);
    gloss = ice * 0.4;
  }
  float ndl = max(dot(n, L), 0.0) * smoothstep(-0.05, 0.12, dot(N, L));
  float spec = pow(max(dot(n, normalize(L + V)), 0.0), 36.0) * gloss * ndl * 1.6;
  vec3 fill = vec3(0.016, 0.018, 0.024) + vec3(0.012, 0.016, 0.026) * pow(1.0 - max(dot(N, V), 0.0), 3.0);
  fragColor = vec4(max(albedo * (ndl * 1.9 + fill * 2.0) + spec * vCol.rgb, vec3(0.0)), 1.0);
}
"#
    )
}

/// Tails, jets, comas, planets and shooting stars: a strip of 40 pieces each, without a buffer of its own.
pub fn plume_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec4 iHead;\nlayout(location = 1) in vec4 iDir;\nlayout(location = 2) in vec4 iBend;\nlayout(location = 3) in vec4 iCol;\n\
         {FRAME_UBO_GLSL}\nout vec2 vAt;\nout float vWide;\nout float vFace;\nflat out vec4 vCol;\nflat out float vSharp;\nflat out float vSeed;\n{}",
        r#"
void main() {
  float t = float(gl_VertexID / 2) / 40.0, v = (gl_VertexID & 1) == 0 ? -1.0 : 1.0;
  vec3 p;
  if (iCol.a > 1.5 && iCol.a < 2.5) {
    float x = 2.0 * t - 1.0;
    p = iHead.xyz + (uCamRightAspect.xyz * x + uCamUpPad.xyz * v) * iBend.w;
    vAt = vec2(x, v);
    vWide = 1.0;
    vFace = 1.0;
  } else {
    // Finer towards the head
    float s = iCol.a > 2.5 ? t : t * t * t;
    p = iHead.xyz + iDir.xyz * iHead.w * s + iBend.xyz * s * s;
    vec3 along = iDir.xyz * iHead.w + 2.0 * iBend.xyz * s, to = p - uCamPosAlt.xyz;
    vec3 side = cross(normalize(along), normalize(to));
    // Seen along its length a ribbon has no face to show
    vFace = iCol.a > 2.5 ? 1.0 : smoothstep(0.04, 0.45, length(side));
    side = length(side) > 1e-4 ? normalize(side) : uCamRightAspect.xyz;
    float w = max(mix(iDir.w, iBend.w, pow(s, 0.65)), length(to) * uCamFwdFov.w / uProjParams.w * 1.6);
    p += side * v * w;
    // The pieces widen: divided out again for each pixel, or their two triangles would not agree
    vAt = vec2(s, v * w);
    vWide = w;
  }
  vCol = iCol;
  vSharp = iDir.w;
  vSeed = float(gl_InstanceID);
  gl_Position = uViewProj * vec4(p, 1.0);
  gl_Position.z = gl_Position.w * 0.5;
}
"#
    )
}

pub fn plume_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\nuniform float uShow;\nin vec2 vAt;\nin float vWide;\nin float vFace;\nflat in vec4 vCol;\nflat in float vSharp;\nflat in float vSeed;\nout vec4 fragColor;\n{}",
        r#"
float h1(float n) { return fract(sin(n * 127.1) * 43758.5453); }
float n1(float x) { float i = floor(x), f = fract(x); return mix(h1(i), h1(i + 1.0), f * f * (3.0 - 2.0 * f)); }
void main() {
  float glow;
  if (vCol.a > 1.5 && vCol.a < 2.5) {
    glow = pow(max(1.0 - length(vAt), 0.0), vSharp);
  } else {
    float s = clamp(vAt.x, 0.0, 1.0), v = clamp(vAt.y / vWide, -1.0, 1.0);
    glow = exp(-v * v * 4.0) * (1.0 - v * v);
    if (vCol.a > 2.5) glow *= pow(1.0 - s, 2.0);
    else {
      glow *= pow(1.0 - s, 1.7) * mix(1.5, 0.45, pow(s, 0.35));
      float q = pow(s, 0.333);
      float rays = n1(v * 5.0 + vSeed * 7.0) * 0.55 + n1(v * 13.0 + vSeed * 3.0 + q * 3.0) * 0.45;
      float knots = n1(q * 16.0 - uPlanetUpTime.w * 0.10 + v * 1.5 + vSeed * 5.0);
      glow *= vCol.a > 0.5 ? 0.25 + 1.3 * rays * rays + 0.35 * knots * rays : 0.75 + 0.35 * rays;
    }
  }
  fragColor = vec4(vCol.rgb * glow * uShow * vFace, 1.0);
}
"#
    )
}

/// Asteroids too far off to be more than a point.
pub fn speck_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec4 aPos;\nuniform vec3 uOff;\nuniform float uShow;\nout vec3 vCol;\n{FRAME_UBO_GLSL}\n{}",
        r#"
void main() {
  vec3 p = aPos.xyz + uOff;
  float d = distance(p, uCamPosAlt.xyz);
  float b = aPos.w * clamp(1.9e8 / d, 0.14, 1.6) * smoothstep(4.0e4, 6.0e5, d) * uShow;
  float w = fract(aPos.w * 37.0);
  vCol = mix(vec3(1.0, 0.84, 0.66), vec3(0.80, 0.88, 1.0), w) * b;
  gl_Position = uViewProj * vec4(p, 1.0);
  gl_Position.z = gl_Position.w * 0.5;
  gl_PointSize = (1.7 + 1.1 * min(b, 1.0)) * max(uProjParams.w / 1000.0, 0.8);
}
"#
    )
}

pub fn speck_fs() -> String {
    "#version 300 es\nprecision highp float;\nin vec3 vCol;\nout vec4 fragColor;\nvoid main() {\n  float r = length(gl_PointCoord - 0.5) * 2.0;\n  fragColor = vec4(vCol * smoothstep(1.0, 0.2, r), 1.0);\n}\n".into()
}

/// Boulders in rivers: `aPos` on a unit ball, dented and set into the bed.
pub fn stone_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec3 aPos;\nlayout(location = 1) in vec4 aAt;\nlayout(location = 2) in vec4 aLook;\n\
         {FRAME_UBO_GLSL}\nuniform vec3 uBase;\nuniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec4 vCol;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vFade;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
// `aAt`: place and radius; `aLook`: height above the water, turn, hue
vec3 shapeOf(vec3 p) {
  vec3 q = p * 1.15 + aLook.z * 17.0;
  float dent = pNoise3Grad(q, 64.0).x * 0.62 + pNoise3Grad(q * 2.3 + 5.0, 64.0).x * 0.26 + pNoise3Grad(q * 5.1, 64.0).x * 0.10;
  return p * (0.62 + 0.72 * dent) * vec3(1.12, 0.86, 0.94);
}
void main() {
  vec3 up = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz;
  vec3 e = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up)), n = cross(up, e);
  float cs = cos(aLook.y), sn = sin(aLook.y);
  mat3 turn = mat3(e * cs + n * sn, up, e * sn - n * cs);
  vec3 t1 = normalize(cross(aPos, abs(aPos.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0))), t2 = cross(aPos, t1);
  vec3 s = shapeOf(aPos), nl = normalize(cross(shapeOf(normalize(aPos + t1 * 0.10)) - s, shapeOf(normalize(aPos + t2 * 0.10)) - s));
  if (dot(nl, aPos) < 0.0) nl = -nl;
  // Its top stands `aLook.x` out of the water
  float high = s.y * aAt.w - (0.84 * aAt.w - aLook.x);
  vec3 p = aAt.xyz + uBase + turn * vec3(s.x * aAt.w, 0.0, s.z * aAt.w) + up * high;
  float dist = distance(p, uCamPosAlt.xyz), km = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(km, 0.01)) + (p - uCamPosAlt.xyz) * 0.001;
  float r = max(length(roKm), ATMO_RE + 0.01), sunH = dot(up, sunDir), day = smoothstep(-0.14, 0.14, sunH);
  vSunLit = sampleTransmittance(uTransmittanceLut, r, sunH) * uSunDirInt.w * 0.135 * evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, km);
  vAmbSky = max(sampleMultiScatter(uMultiScatterLut, r, sunH) * uSunDirInt.w * 0.5, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * day) + nightLight(uPlanetUpTime.xyz, day);
  vWorld = p;
  vNormal = turn * nl;
  float grain = pNoise3Grad(aPos * 7.0 + aLook.z * 31.0, 64.0).x;
  vec3 rock = mix(vec3(0.33, 0.30, 0.26), vec3(0.47, 0.46, 0.43), aLook.z) * (0.72 + 0.56 * grain);
  // Moss on top, dark and wet at the foot
  rock = mix(rock, vec3(0.13, 0.19, 0.06), smoothstep(0.55, 0.95, nl.y) * smoothstep(0.42, 0.62, grain) * step(0.35, aLook.z) * 0.8);
  rock *= mix(0.38, 1.0, smoothstep(0.02, 0.28, high));
  vCol = vec4(rock, 0.0);
  vFade = 1.0 - smoothstep(230.0, 300.0, dist);
  gl_Position = uViewProj * vec4(p, 1.0);
}
"#
    )
}

pub fn falls_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec3 aPos;\nlayout(location = 1) in vec3 aOut;\nlayout(location = 2) in vec3 aFlow;\n\
         {FRAME_UBO_GLSL}\nuniform vec3 uRel;\nuniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vOut;\nout vec3 vFlow;\nout vec3 vSunLit;\nout vec3 vAmbSky;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 p = aPos + uRel;
  float dist = distance(p, uCamPosAlt.xyz);
  // Far off the ground is drawn coarser and the edge less steep: stay in front of it
  p += aOut * min(dist * 0.005, 70.0) * smoothstep(300.0, 1500.0, dist) * step(0.0, aFlow.y);
  vec3 up = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz;
  float km = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(km, 0.01)) + (p - uCamPosAlt.xyz) * 0.001;
  float r = max(length(roKm), ATMO_RE + 0.01), sunH = dot(up, sunDir), day = smoothstep(-0.14, 0.14, sunH);
  float cloud = evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, km);
  vSunLit = sampleTransmittance(uTransmittanceLut, r, sunH) * uSunDirInt.w * 0.135 * cloud;
  vAmbSky = max(sampleMultiScatter(uMultiScatterLut, r, sunH) * uSunDirInt.w * 0.5, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * day) + nightLight(uPlanetUpTime.xyz, day);
  vWorld = p;
  vOut = aOut;
  vFlow = aFlow;
  gl_Position = uViewProj * vec4(p, 1.0);
}
"#
    )
}

/// Clots of water that break out of the falls: thrown over the edge, slowed by the air each after its size, and
/// tossed up again from the pool.
pub fn drops_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec4 aLip;\nlayout(location = 1) in vec4 aOut;\n\
         {FRAME_UBO_GLSL}\nuniform vec3 uRel;\nuniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n\
         const float DROP = {:?};\nout vec2 vQ;\nout vec4 vLook;\nout vec3 vLit;\n{ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        seamoon_core::wonders::DROP_M,
        r#"
void main() {
  vec3 up = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz, outw = aOut.xyz, side = cross(up, outw);
  float s1 = aLip.w, s2 = aOut.w, s3 = fract(s1 * 17.3 + s2 * 5.1);
  // Small ones soon fall no faster
  float most = mix(26.0, 62.0, s2 * s2), g = 9.81, e = exp(DROP * g / (most * most));
  float land = log(e + sqrt(e * e - 1.0)) * most / g, toss = mix(5.0, 17.0, s3 * s3), hop = 2.0 * toss / g;
  float t = fract(uPlanetUpTime.w / (land + hop) + s1 * 7.0) * (land + hop);
  float run = 4.6 + 3.6 * s3 * s3, size, alpha;
  vec3 p, v;
  if (t < land) {
    float x = g * t / most, c = 0.5 * (exp(x) + exp(-x));
    v = outw * run - up * (most * sqrt(max(1.0 - 1.0 / (c * c), 0.0)));
    p = outw * (1.2 + run * t) - up * (most * most / g * log(c) - 0.3);
    size = mix(0.35, 1.5, s2) * (0.5 + 0.35 * t);
    alpha = smoothstep(0.35, 1.3, t) * 0.85;
  } else {
    float b = t - land, a = (s1 * 91.0 - floor(s1 * 91.0) - 0.5) * 3.0;
    vec3 way = outw * cos(a) + side * sin(a);
    v = way * toss * 0.45 + up * (toss - g * b);
    p = outw * (1.2 + run * land) - up * DROP + way * (toss * 0.45 * b) + up * (toss * b - 0.5 * g * b * b);
    size = mix(0.8, 2.6, s2) * (0.6 + b);
    alpha = 0.75 * (1.0 - b / hop);
  }
  p += aLip.xyz + uRel;
  vec3 eye = uCamPosAlt.xyz - p;
  float dist = length(eye);
  eye /= max(dist, 0.01);
  vec3 along = v - eye * dot(v, eye);
  float speed = length(along);
  along = speed > 0.1 ? along / speed : up;
  alpha *= smoothstep(1.5, 9.0, dist) * (1.0 - smoothstep(1500.0, 2500.0, dist));
  vQ = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
  // Never thinner than can be seen
  size = max(size, dist * 0.0011);
  p += cross(along, eye) * (vQ.x * size) + along * (vQ.y * size * (1.0 + 0.055 * speed));
  float sunH = dot(up, sunDir), day = smoothstep(-0.14, 0.14, sunH), km = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(km, 0.01)) + (p - uCamPosAlt.xyz) * 0.001;
  float r = max(length(roKm), ATMO_RE + 0.01), away = dot(eye, -sunDir);
  vec3 sun = sampleTransmittance(uTransmittanceLut, r, sunH) * uSunDirInt.w * 0.135 * evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, km);
  vec3 sky = max(sampleMultiScatter(uMultiScatterLut, r, sunH) * uSunDirInt.w * 0.5, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * day) + nightLight(uPlanetUpTime.xyz, day);
  // Bright against the sun
  vLit = vec3(0.90, 0.94, 0.96) * (sun * (0.55 + 0.25 * max(dot(outw, sunDir), 0.0) + 0.8 * pow(max(away, 0.0), 6.0)) + sky * 0.9);
  vLook = vec4(s1 * 13.0, s2 * 7.0, alpha, size);
  gl_Position = alpha > 0.01 ? uViewProj * vec4(p, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);
}
"#
    )
}

pub fn drops_fs() -> String {
    r#"#version 300 es
precision highp float;
uniform sampler2D uRipple;
in vec2 vQ;
in vec4 vLook;
in vec3 vLit;
out vec4 fragColor;
void main() {
  vec4 n = texture(uRipple, vLook.xy + vQ * vec2(0.09, 0.13));
  float a = vLook.z * smoothstep(0.25, 0.75, (1.0 - dot(vQ, vQ)) * 0.75 + (n.z - 0.5) * 1.5 + (n.w - 0.4) * 0.5);
  if (fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) >= a) discard;
  fragColor = vec4(vLit * (0.78 + 0.44 * n.z), 1.0);
}
"#.to_string()
}

pub fn falls_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vOut;\nin vec3 vFlow;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nout vec4 fragColor;\n{}",
        r#"
float fh(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float fn(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(fh(i), fh(i + vec2(1, 0)), f.x), mix(fh(i + vec2(0, 1)), fh(i + vec2(1, 1)), f.x), f.y);
}
void main() {
  float t = uPlanetUpTime.w, x = vFlow.x, fall = vFlow.y, pool = vFlow.z;
  vec3 up = uPlanetUpTime.xyz, sun = uSunDirInt.xyz;
  float dist = distance(vWorld, uCamPosAlt.xyz), fine = 1.0 - smoothstep(300.0, 1600.0, dist);
  // Threads that keep their place in the falling water: they run with the time it left the edge
  float left = fall - t;
  float a = fn(vec2(x * 0.11, left * 1.1)), b = fn(vec2(x * 0.42 + 7.0, left * 2.3)), c = mix(0.5, fn(vec2(x * 1.7, left * 5.0)), fine);
  float thread = a * 0.42 + b * 0.36 + c * 0.22;
  float torn = smoothstep(0.1, 3.4, max(fall, 0.0));
  float white = clamp(smoothstep(0.60 - 0.42 * torn, 0.86 - 0.28 * torn, thread) + 0.25 * torn, 0.0, 1.0);
  // Through the lip the light shines green
  white *= smoothstep(-0.05, 0.35, fall);
  vec3 water = mix(vec3(0.018, 0.085, 0.130), vec3(0.08, 0.34, 0.33), smoothstep(-0.35, 0.45, fall) * (1.0 - 0.7 * torn));
  float alpha = 1.0;
  vec3 N = normalize(vOut + up * 0.35);
  if (pool > 0.0) {
    // Boiling foam that breaks up on its way out
    float f = fn(vec2(x * 0.16, pool * 9.0 - t * 0.55)) * 0.6 + fn(vec2(x * 0.6, pool * 34.0 - t * 1.6)) * 0.4;
    white = 0.92;
    alpha = smoothstep(pool - 0.28, pool + 0.12, f + 0.18);
    N = up;
  } else if (fall < 0.0) {
    alpha = smoothstep(-0.8, -0.1, fall);
    N = up;
  }
  if (fall < 0.6) alpha *= smoothstep(560.0, 530.0, abs(x));
  if (alpha < 0.999 && fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) >= alpha) discard;
  vec3 albedo = mix(water, vec3(0.90, 0.94, 0.96), white) * (0.80 + 0.32 * thread);
  float sunVis = dot(up, sun) > -0.02 && dist < 700.0 ? sampleSunShadow(vWorld, N, sun) : 1.0;
  float lit = 0.30 + 0.70 * clamp(dot(N, sun) * 0.7 + 0.3, 0.0, 1.0);
  fragColor = vec4(albedo * (vSunLit * lit * sunVis + vAmbSky * 0.9), 1.0);
}
"#
    )
}

pub fn wild_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n{DEEP_GLSL}\n{MOON_ROCK_GLSL}\n{PERIODIC_NOISE_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec4 vCol;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vFade;\n\
         out vec4 fragColor;\n{}",
        r#"
void main() {
  if (vFade < 0.995 && fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) >= vFade) discard;
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 N = normalize(vNormal);
  // Leaves and fins are seen from both sides; light that falls on a leaf shines through to the other
  bool leaf = vCol.a > 0.003 && vCol.a < 0.005;
  if (leaf ? dot(N, uPlanetUpTime.xyz) < 0.0 : dot(N, V) < 0.0) N = -N;
  vec3 sunDir = uSunDirInt.xyz;
  float dist = distance(uCamPosAlt.xyz, vWorld), facing = dot(N, sunDir);
  vec3 albedo = vCol.rgb;
  bool ice = vCol.a > 0.006 && vCol.a < 0.008;
  if (ice && dist < 400.0) {
    // Firn: hollows as wide as a hand and wider, hardly any darker
    vec3 q = vWorld + uOriginModMobile.xyz, slope = vec3(0.0);
    float f = 0.25;
    for (int i = 0; i < 4; i++) {
      float w = 1.0 - smoothstep(0.12, 0.5, f * dist * 0.0013);
      if (w > 0.0) slope += pNoise3Grad(q * f, 4096.0 * f).yzw * w * (0.20 - 0.03 * float(i));
      f *= 4.0;
    }
    N = normalize(N - (slope - N * dot(slope, N)));
  }
  if (vCol.a > 0.001 && vCol.a < 0.003 && dist < 120.0) {
    // Stone and bark: grain in three sizes, each while it is larger than a pixel
    vec3 q = vWorld + uOriginModMobile.xyz, slope = vec3(0.0);
    float tone = 0.0, f = 1.5;
    for (int i = 0; i < 3; i++) {
      float w = 1.0 - smoothstep(0.12, 0.5, f * dist * 0.0013);
      if (w > 0.0) {
        vec4 n = pNoise3Grad(q * f, 4096.0 * f);
        slope += n.yzw * w * (0.30 + 0.10 * float(i));
        tone += (n.x - 0.5) * w;
      }
      f *= 4.0;
    }
    N = normalize(N - (slope - N * dot(slope, N)));
    albedo *= 1.0 + 0.75 * tone;
  }
  if (dot(uMoonUp, uMoonUp) > 0.5) {
    float s = dist < 700.0 ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
    fragColor = vec4(moonRock(albedo, 1.0, N, V, sunDir, s), 1.0);
    return;
  }
  vec3 up = uPlanetUpTime.xyz;
  float sunH = dot(up, sunDir);
  float ndl = dot(N, sunDir);
  float lit = clamp(ndl * 0.80 + 0.20, 0.0, 1.0);
  if (leaf) lit = 0.12 + 0.80 * max(ndl, 0.0) + 0.34 * max(-ndl, 0.0);
  // Stone lets no light through, and its far side is dark whatever the shadow map says
  if (vCol.a > 0.001 && vCol.a < 0.003) lit = max(ndl, 0.0) * smoothstep(-0.06, 0.10, facing);
  float sunVis = (sunH > -0.02 && dist < 700.0) ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
  float sky = 0.62 + 0.38 * dot(N, up);
  vec3 col = albedo * (vSunLit * lit * sunVis + vAmbSky * sky);
  if (ice) {
    // What has gone through it comes out blue, on the far side and at the thin rims
    float thin = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.0), against = pow(max(-dot(V, sunDir), 0.0), 3.0);
    col += albedo * vSunLit * vec3(0.10, 0.30, 0.40) * (0.20 * (1.0 - lit * sunVis) + 0.4 * thin * against);
  }
  vec3 H = normalize(sunDir + V);
  col += vSunLit * sunVis * pow(max(dot(N, H), 0.0), 26.0) * 0.10 * step(0.0, ndl);
  if (uFlags.z > 0.01) {
    vec3 q = vWorld + uOriginModMobile.xyz;
    col += albedo * vSunLit * caustics(q, uPlanetUpTime.w) * max(dot(N, up), 0.0) * exp(-uFlags.z / 16.0) * 1.1;
    col += albedo * diverLamp(vWorld, N);
  } else col *= seaThrough(-(uCamPosAlt.w * 1000.0 + dot(vWorld - uCamPosAlt.xyz, up)));
  float night = smoothstep(0.16, -0.06, sunH);
  if (night > 0.005 && dist < 200.0 && uFlags.z < 0.01) col += evalCityLights(vWorld, N, V, 0.7, albedo);
  float glow = vCol.a >= 5.0 ? (vCol.a - 5.0) * night : vCol.a;
  col += albedo * glow * (0.85 + 0.25 * sin(uPlanetUpTime.w * 1.3 + vWorld.x));
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

pub fn shadow_wild_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec3 aPos;\nlayout(location = 1) in vec3 aNormal;\nlayout(location = 2) in vec4 aColMove;\n{FRAME_UBO_GLSL}\n{WILD_PLACE_GLSL}\nuniform mat4 uLightVP;\n{}",
        r#"
void main() {
  vec3 n = aNormal;
  gl_Position = uLightVP * vec4(wildPlace(n, aColMove.a), 1.0);
}
"#
    )
}

/// Things in the air and in the water: `uKind` = kind, strength, number, height above ground; `uPlume` = foot of a
/// column of smoke and its size.
pub fn nature_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{DEEP_GLSL}\n\
         uniform vec4 uKind;\nuniform vec4 uPlume;\n\
         uniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\n\
         out vec2 vUv;\nout vec4 vCol;\nout float vZ;\nflat out vec3 vShape; // kind, seed, softness (m)\n\
         #define SEA_TILES\n{SEA_TILES_GLSL}\n{ATMO_COMMON_GLSL}\n{}",
        r#"
vec4 rnd4(float i) {
  vec4 q = fract(vec4(i) * vec4(0.1031, 0.1030, 0.0973, 0.1099) + vec4(0.17, 0.43, 0.71, 0.29));
  q += dot(q, q.wzxy + 33.33);
  return fract((q.xxyz + q.yzzw) * q.zywx);
}
void main() {
  int kind = int(uKind.x + 0.5);
  float id = float(gl_InstanceID), t = uPlanetUpTime.w;
  vec4 r = rnd4(id + 1.0), q = rnd4(id * 1.7 + 311.0);
  vec2 c = vec2(gl_VertexID == 1 || gl_VertexID == 2 || gl_VertexID == 4 ? 1.0 : -1.0, gl_VertexID == 2 || gl_VertexID == 4 || gl_VertexID == 5 ? 1.0 : -1.0);
  vec3 up = uPlanetUpTime.xyz, cam = uCamPosAlt.xyz;
  vec3 east = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up)), north = cross(up, east);
  vec3 rightC = uCamRightAspect.xyz, upC = uCamUpPad.xyz;
  float sunH = dot(up, uSunDirInt.xyz);
  float day = smoothstep(-0.14, 0.14, sunH);
  float rKm = ATMO_RE + max(uCamPosAlt.w, 0.01);
  vec3 sun = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 light = sun * 0.55 + sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w * 0.5 * (0.08 + 0.92 * day) + nightLight(uPlanetUpTime.xyz, day);
  vUv = c;
  vShape = vec3(uKind.x, r.w, 0.05);
  vec3 p, ax = rightC, ay = upC;
  vec4 col;
  if (kind < 20) {
    // A box around the camera, tied to the ground so that one moves through it
    // Rain and snow have a second layer farther off, with larger pieces
    bool wide = kind <= 2 && gl_InstanceID % 2 == 1;
    float box = wide || kind == 6 || kind == 11 ? 64.0 : kind == 8 || kind == 9 ? 32.0 : 16.0;
    vec3 wind = east * 1.4 + north * 0.6;
    vec3 vel = vec3(0.0);
    float size = 0.02;
    vec3 wob = vec3(sin(t * 0.9 + r.x * 40.0), sin(t * 0.7 + r.y * 40.0), sin(t * 0.8 + r.z * 40.0));
    if (kind == 1) vel = -up * (8.5 + 1.5 * r.w) + wind * (1.4 + 2.6 * smoothstep(0.6, 1.0, uKind.y));
    else if (kind == 2) vel = -up * (0.9 + 0.7 * r.w) + wind * (0.7 + uKind.y);
    else if (kind == 3) vel = wind * (9.0 + 4.0 * r.w) + up * 0.4 * sin(r.x * 50.0);
    else if (kind == 4) vel = -up * (0.45 + 0.3 * r.w) + wind * 0.55;
    else if (kind == 5) vel = -up * (0.6 + 0.4 * r.w) + wind * 0.5;
    else if (kind == 6) vel = wind * 0.05;
    else if (kind == 7) vel = -up * 0.06 + east * 0.10;
    else if (kind == 8) vel = up * (0.7 + 0.5 * r.w);
    else if (kind == 9) vel = -up * (0.5 + 0.4 * r.w) + wind * 0.6;
    else if (kind == 10) vel = wind * 0.08 + up * 0.02;
    else vel = east * 0.05;
    p = mod(r.xyz * box + vel * t - (uOriginModMobile.xyz + cam), box) - box * 0.5;
    p += wob * (kind == 1 || kind == 3 ? 0.0 : 0.28);
    if (kind == 6) {
      // Fireflies keep to the grass
      p -= up * dot(p, up);
      p += up * (0.35 + 2.6 * q.x * q.x + 0.3 * wob.x - uKind.w);
    }
    float d = length(p), edge = 1.0 - smoothstep(box * 0.36, box * 0.5, d);
    // Petals, leaves and pollen come from the trees: none of them above the crowns
    if (kind == 4 || kind == 5 || kind == 10) edge *= 1.0 - smoothstep(4.5, 9.0, uKind.w + dot(p, up));
    p += cam;
    if (kind == 1) {
      vec3 v = normalize(vel);
      ay = v * (0.20 + 0.14 * r.w) * (wide ? 2.4 : 1.0);
      ax = normalize(cross(v, p - cam)) * max(0.004, d * 0.0011);
      col = vec4(light * 1.1 + 0.02, 0.32);
    } else if (kind == 2) {
      size = max(0.011 + 0.012 * q.y, d * 0.0021);
      col = vec4(light * 1.2, 0.95);
    } else if (kind == 3) {
      vec3 v = normalize(vel);
      ay = v * (0.10 + 0.28 * r.w);
      ax = normalize(cross(v, p - cam)) * max(0.004, d * 0.0013);
      col = vec4(light * vec3(0.90, 0.66, 0.40) * 1.2, 0.55);
    } else if (kind == 4 || kind == 5) {
      float a = t * (1.2 + 2.0 * r.w) + r.x * 40.0, b = t * (0.9 + q.y) + r.y * 40.0;
      size = max(kind == 4 ? 0.026 + 0.012 * q.y : 0.050 + 0.030 * q.y, d * 0.0024);
      ax = normalize(vec3(cos(a), sin(a) * cos(b), sin(b)));
      ay = normalize(cross(ax, vec3(sin(b), 0.4, cos(a))));
      vec3 base = kind == 4 ? mix(vec3(0.95, 0.60, 0.70), vec3(0.98, 0.82, 0.88), q.z) : mix(vec3(0.72, 0.16, 0.03), vec3(0.82, 0.52, 0.06), q.z);
      col = vec4(base * light * 1.2, 1.0);
    } else if (kind == 6) {
      size = 0.07 + 0.0050 * d;
      float on = smoothstep(0.35, 1.0, sin(t * (1.1 + r.w) + r.x * 50.0));
      col = vec4(vec3(0.62, 1.0, 0.16) * 2.4 * on, 0.0);
    } else if (kind == 7) {
      size = max(0.005 + 0.007 * q.y, d * 0.0012);
      col = vec4(seaDim(p) * light * 0.8 + diverLamp(p, normalize(cam - p)) * 0.5, 0.45);
    } else if (kind == 8) {
      size = 0.012 + 0.03 * q.y * q.y;
      col = vec4(seaDim(p) * light, 0.35);
      if (dot(p - cam, up) > uFlags.z) edge = 0.0;
    } else if (kind == 9) {
      size = max(0.014 + 0.020 * q.y, d * 0.0016);
      col = vec4(light * 0.16 + (q.z > 0.94 ? vec3(1.6, 0.4, 0.05) : vec3(0.0)), 0.9);
    } else if (kind == 10) {
      size = max(0.006 + 0.004 * q.y, d * 0.0012);
      col = vec4(light * vec3(1.0, 0.95, 0.70) * (0.5 + 0.5 * wob.y), 0.25);
    } else {
      size = 0.035 + 0.05 * q.y + 0.001 * d;
      float on = smoothstep(0.2, 1.0, sin(t * (0.5 + r.w) + r.x * 50.0));
      col = vec4(mix(vec3(0.08, 0.45, 1.0), vec3(0.10, 1.0, 0.70), q.z) * 1.3 * on, 0.0);
    }
    if (kind != 1 && kind != 3) { ax *= size; ay *= size; }
    float a = edge * min(uKind.y * 1.5, 1.0) * smoothstep(0.25, 0.8, d);
    vCol = col * a;
  } else {
    float n = uKind.z, s = uPlume.w;
    vec3 foot = uPlume.xyz, wind = normalize(east * 1.0 + north * 0.45);
    float size, a, life25 = 0.0;
    if (kind == 20) {
      // Ash cloud of a volcano, red underneath
      float life = fract(id / n + t * 0.006);
      p = foot + up * (life * 2600.0) + wind * (life * life * 5200.0) + (r.xyz - 0.5) * (120.0 + 900.0 * life);
      size = 130.0 + 720.0 * life;
      a = smoothstep(0.0, 0.05, life) * (1.0 - smoothstep(0.45, 1.0, life)) * 0.55;
      col = vec4(light * mix(vec3(0.13), vec3(0.30), life) + vec3(1.0, 0.22, 0.03) * 0.9 * exp(-life * 14.0) * (1.0 - 0.75 * day), 1.0);
    } else if (kind == 21) {
      // Steam, with a geyser that spouts now and then
      float seed = fract(dot(foot + uOriginModMobile.xyz, vec3(0.013, 0.017, 0.011)));
      float cyc = fract(t / 38.0 + seed);
      float jet = smoothstep(0.0, 0.03, cyc) * (1.0 - smoothstep(0.20, 0.30, cyc));
      float life = fract(id / n + t * mix(0.16, 0.55, jet));
      float high = mix(3.0, 14.0, jet) * s * 0.4;
      p = foot + up * (high * life * (2.0 - life)) + wind * (life * life * s * 1.8) + (r.xyz - 0.5) * s * (0.12 + 0.9 * life);
      size = s * (0.10 + 0.55 * life);
      a = smoothstep(0.0, 0.1, life) * (1.0 - life) * mix(0.22, 0.5, jet);
      col = vec4(light * 0.95, 1.0);
    } else if (kind == 22) {
      // Black smoker
      float life = fract(id / n + t * 0.10);
      p = foot + up * (life * s * 1.6) + wind * (life * life * s * 0.5) + (r.xyz - 0.5) * s * (0.04 + 0.45 * life);
      size = s * (0.035 + 0.22 * life);
      a = smoothstep(0.0, 0.06, life) * (1.0 - life) * 0.75;
      col = vec4(vec3(0.004, 0.004, 0.005) + diverLamp(p, normalize(cam - p)) * 0.035 + vec3(0.7, 0.14, 0.02) * exp(-life * 26.0) * 0.6, 1.0);
    } else if (kind == 24) {
      // Spray over the pool of a waterfall
      float life = fract(id / n + t * 0.045 + r.w);
      p = foot + up * (4.0 + life * (55.0 + 75.0 * r.y)) + wind * (life * life * 60.0) + (r.xyz - 0.5) * vec3(120.0, 26.0, 120.0);
      size = 16.0 + 48.0 * life;
      a = smoothstep(0.0, 0.12, life) * (1.0 - life) * 0.55;
      col = vec4(light * 1.05, 1.0);
    } else if (kind == 25) {
      // The swell bursts on a rock: a fan of drops on one side, then on another, and the haze it leaves
      float seed = fract(dot(foot + uOriginModMobile.xyz, vec3(0.0137, 0.0171, 0.0119)));
      float beat = 4.2 + 2.0 * seed, cyc = t / beat + seed * 7.0 + float(gl_InstanceID % 2) * 0.46, turn = floor(cyc) * 2.0 + float(gl_InstanceID % 2);
      float strong = 0.35 + 0.65 * fract(sin(turn * 12.9898 + seed * 78.0) * 43758.5453);
      float side = 0.45 + 1.1 * (fract(sin(turn * 4.1 + seed * 31.0) * 9631.7) - 0.5);
      float life = fract(cyc) * beat - 0.45 * r.w;
      bool haze = r.y > 0.72;
      life25 = life;
      float an = side + (r.x - 0.5) * 2.2;
      vec3 off = east * cos(an) + north * sin(an);
      float up0 = (haze ? 3.4 : 5.0 + 4.6 * q.x) * uKind.y * strong * (1.0 - 0.45 * abs(r.x - 0.5) * 2.0);
      vec3 v = up * up0 + off * (0.6 + 1.6 * q.y) + wind * 0.5;
      p = foot + off * s * (0.85 + 0.25 * q.z) + v * life * (haze ? 0.75 : 1.0) - up * (haze ? 0.9 : 4.9) * life * life;
      size = (haze ? 0.7 + 1.5 * life : 0.030 + 0.13 * q.w * q.w * q.w + 0.07 * life) * (0.7 + 0.10 * s) + 0.0012 * distance(p, cam);
      a = step(0.0, life) * (1.0 - smoothstep(haze ? 0.9 : 0.8, haze ? 2.4 : 1.7, life)) * (haze ? 0.11 : 0.55) * smoothstep(-0.4, 0.2, dot(p - foot, up)) * (0.4 + 0.6 * strong);
      col = vec4(light * 1.15, 1.0);
    } else if (kind == 26) {
      // What the gale tears off the crests: drops in long arcs, veils of spray, and where a great wave breaks a cloud of it.
      // They are strewn over a square that goes along with the eye, and show where there is a breaking crest right now
      float box = SEA_TILE_M.x / 3.0, blows = uSeaPlane[1].w, high = max(seaHigh(), 0.5);
      vec3 along = uSeaPlane[0].xyz, right = uSeaPlane[1].xyz;
      along = normalize(along - up * dot(along, up));
      right = normalize(right - up * dot(right, up));
      // Drops fly in sheaves, all of one from the same spot of the same crest
      float whole = 0.62 * n, sheaf = floor(id / 110.0);
      bool drop = id < whole;
      vec4 g4 = drop ? rnd4(sheaf * 3.1 + 17.0) : vec4(q.x, q.y, r.z, r.w);
      float lasts = 1.4 + 1.2 * g4.x, turn = t / lasts + g4.z * 7.0, life = fract(turn);
      vec4 e = rnd4((drop ? sheaf + 5000.0 : id) * 1.3 + floor(turn) * 71.0);
      vec3 level = cam - up * (uCamPosAlt.w * 1000.0);
      // Where it left the water, moving with the crest, and how far the wind has blown it ahead of that
      vec2 at = (fract(e.xy + vec2(t * 13.0 / box, 0.0) - seaSpot(0, 0, level).xy * 3.0) - 0.5) * box;
      vec3 rest = level + along * at.x + right * at.y;
      vec4 far = vec4(0.0);
      vec4 w = textureLod(uSeaWay, seaSpot(0, 0, rest), 1.0), w1 = textureLod(uSeaWay, seaSpot(0, 1, rest), 1.0);
      float crest = smoothstep(0.90, 0.55, w.w + 0.5 * (w1.w - 1.0)) * smoothstep(0.02, 0.20, w.y / high);
      crest = max(crest, 0.5 * smoothstep(0.20, 0.42, w.y / high));
      bool cloud = r.y > 0.82;
      float strong = uKind.y * crest;
      p = rest + along * (w.x + w1.x) + right * (w.z + w1.z) + up * (w.y + w1.y);
      p += along * (life * lasts * blows * (drop ? 0.45 : 0.30)) + (right * (r.x - 0.5) + along * (r.z - 0.5)) * (drop ? 5.0 + life * 13.0 : 3.0);
      float rise = drop ? (2.0 + 19.0 * q.y * q.x * (0.35 + 0.65 * g4.y)) * sqrt(high / 11.0) * lasts * life - 3.9 * lasts * lasts * life * life : (cloud ? 7.5 : 1.8) * high * 0.14 * sqrt(life) * (0.5 + q.y) + 0.2;
      p += up * rise;
      size = drop ? 0.024 + 0.12 * q.w * q.w * q.w * q.w + 0.0015 * distance(p, cam) : (cloud ? 2.0 + 5.0 * life : 0.7 + 2.3 * life) * (0.7 + 0.6 * q.z);
      a = smoothstep(0.0, 0.10, life) * (1.0 - smoothstep(0.45, 1.0, life)) * strong * (drop ? 0.80 : cloud ? 0.34 : 0.19);
      a *= 1.0 - smoothstep(box * 0.34, box * 0.49, length(at));
      if (a < 0.004) size = 0.0;
      col = vec4(light * 0.95, 1.0);
      ax = normalize(along * 0.8 + up * (0.9 - 2.4 * life) * (0.4 + q.y));
      if (drop) { ay = normalize(cross(ax, p - cam)); ax *= 2.4; }
      else { ax = rightC * 1.7; ay = upC * 0.8; }
    } else {
      // Lava bombs
      float cyc = t * 0.16 + r.w;
      float life = fract(cyc) * 6.2;
      vec4 e = rnd4(id + floor(cyc) * 37.0);
      vec3 v = up * (45.0 + 55.0 * e.x) + (east * (e.y - 0.5) + north * (e.z - 0.5)) * 46.0;
      p = foot + v * life - up * 4.9 * life * life;
      size = 1.5 + 3.0 * e.w * e.w + 0.0010 * distance(p, cam);
      a = 1.0 - smoothstep(4.5, 6.2, life);
      col = vec4(vec3(1.0, 0.24, 0.03) * 4.0, 0.0);
    }
    float d = distance(p, cam);
    a *= smoothstep(size * 0.3, size * 1.4, d);
    if (kind == 25 && r.y <= 0.72) {
      ay = normalize(up * (life25 - 0.9) + rightC * 0.25 * (r.x - 0.5)) ;
      ax = normalize(cross(ay, p - cam)) * size;
      ay *= size * 2.1;
    } else {
      ax *= size;
      ay *= size;
    }
    a *= exp(-d * (kind == 22 ? 0.035 : 0.00003));
    vShape.z = size * 0.6;
    vCol = vec4(col.rgb * a, col.a * a);
  }
  gl_Position = uViewProj * vec4(p + ax * c.x + ay * c.y, 1.0);
  vZ = gl_Position.w;
}
"#
    )
}

pub fn nature_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\nuniform sampler2D uDepthTex;\nuniform vec2 uViewSize;\nin vec2 vUv;\nin vec4 vCol;\nin float vZ;\nflat in vec3 vShape;\nout vec4 fragColor;\n{}",
        r#"
float h2(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float vn(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y);
}
void main() {
  float r = length(vUv), a;
  int kind = int(vShape.x + 0.5);
  if (kind == 1 || kind == 3) a = (1.0 - abs(vUv.x)) * (1.0 - abs(vUv.y));
  else if (kind == 4 || kind == 5) a = step(abs(vUv.x) * (kind == 4 ? 1.35 : 1.7), 1.0 - vUv.y * vUv.y);
  else if (kind == 8) a = smoothstep(1.0, 0.85, r) * (0.25 + 0.75 * smoothstep(0.5, 0.9, r)) + smoothstep(0.35, 0.1, length(vUv - vec2(-0.35, 0.4)));
  else if (kind == 6 || kind == 11 || kind == 23) a = exp(-r * r * 5.0) * smoothstep(1.0, 0.7, r);
  else if (kind >= 20) {
    vec2 q = vUv * 1.6 + vShape.y * 37.0;
    float f = vn(q) * 0.55 + vn(q * 2.3) * 0.30 + vn(q * 5.1) * 0.15;
    a = smoothstep(1.0, 0.25, r + (f - 0.5) * 0.9);
    // Torn by the wind, not fog
    if (kind == 26 && vShape.z > 0.25) a *= 0.25 + 0.95 * smoothstep(0.40, 0.68, vn(q * vec2(2.2, 4.4)) * 0.6 + vn(q * vec2(5.0, 11.0)) * 0.4);
  } else a = smoothstep(1.0, 0.4, r);
  if (a * max(vCol.a, max(vCol.r, vCol.g)) < 0.002) discard;
  // Drawn over the finished picture: hide behind the scene, and to its brightness
  float d = texelFetch(uDepthTex, ivec2(gl_FragCoord.xy * vec2(textureSize(uDepthTex, 0)) / uViewSize), 0).r, n = uProjParams.x, f = uProjParams.y;
  bool rev = uProjParams.z > 0.5;
  bool sky = rev ? d <= 1e-12 : d >= 1.0 - 1e-6;
  float z = sky ? 1e9 : (n * f) / max(rev ? n + d * (f - n) : f - d * (f - n), 1e-7);
  a *= clamp((z - vZ) / vShape.z, 0.0, 1.0);
  if (a < 0.002) discard;
  float w = vCol.a > 0.001 ? vCol.a : 1.0;
  fragColor = vec4(pow(1.0 - exp(-vCol.rgb / w * 1.5), vec3(1.0 / 2.2)) * w, vCol.a) * a;
}
"#
    )
}

pub fn prop_vs(instanced: bool) -> String {
    let place = if instanced { ITEM_PLACE_GLSL } else { "uniform vec3 uCellOffset;\nvec3 place(out vec3 n, out vec4 c) { n = aNormal; c = aColEmis; return aPos + uCellOffset; }\n" };
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec4 aColEmis;\n\
         {FRAME_UBO_GLSL}\n\
         {place}uniform vec2 uFadeRange;\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec4 vColEmis;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vFarAlpha;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 nrm;
  vec4 colEmis;
  vec3 wPos = place(nrm, colEmis);
  float dist = distance(uCamPosAlt.xyz, wPos);
  float farAlpha = 1.0 - smoothstep(uFadeRange.x, uFadeRange.y, dist);

  vec3 up = uPlanetUpTime.xyz;
  vec3 sunDir = uSunDirInt.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.01)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, uPlanetUpTime.w, uFlags.y, camAltKm);

  vWorld = wPos;
  vNormal = normalize(nrm);
  vColEmis = colEmis;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.50, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * dayAmt) + nightLight(normalize(vNormal), dayAmt);
  vFarAlpha = farAlpha;
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// The signs of `seamoon_core::signs`: `uv` on the panel, the two numbers of `Sign::code`, seconds.
/// `glow` tells how much of the colour is light of its own.
const SIGN_GLSL: &str = r#"
const vec3 SIGN_PAL[15] = vec3[15](
  vec3(1.0, 0.07, 0.50), vec3(0.04, 0.80, 1.0), vec3(0.50, 0.15, 1.0), vec3(1.0, 0.46, 0.07), vec3(0.10, 1.0, 0.56),
  vec3(1.0, 0.10, 0.10), vec3(0.05, 0.13, 0.46), vec3(0.03, 0.34, 0.15), vec3(0.46, 0.04, 0.08), vec3(1.0, 0.82, 0.56),
  vec3(0.86, 0.60, 0.18), vec3(0.30, 0.14, 0.06), vec3(1.0, 0.42, 0.58), vec3(0.14, 0.48, 0.90), vec3(1.0, 0.74, 0.06));

// Letter `i` of a word: its number in the atlas, plus 32768 for a running script (see `Atlas::table`)
int signLetter(int word, int i) {
  ivec2 at = ivec2(word % 128 * 16 + i * 2, textureSize(uSignAtlas, 0).y - 64 + word / 128);
  return int(texelFetch(uSignAtlas, at, 0).r * 255.0 + 0.5) + 256 * int(texelFetch(uSignAtlas, at + ivec2(1, 0), 0).r * 255.0 + 0.5);
}

// Coverage of the lettering at `run` characters along the word, `across` it from 0 to 1
float signGlyph(float run, float across, bool horiz, float n, int word, vec2 dx, vec2 dy) {
  float ci = clamp(floor(run), 0.0, n - 1.0);
  int id = signLetter(word, int(ci));
  vec2 c = horiz ? vec2(run - ci, across) : vec2(across, run - ci);
  if (id >= 32768) {
    id -= 32768;
    // Running scripts lie on their side on a vertical sign
    if (!horiz) {
      c = vec2(c.y, 1.0 - c.x);
      dx = vec2(dx.y, -dx.x);
      dy = vec2(dy.y, -dy.x);
    }
  }
  vec2 cell = vec2(float(id % 32), float(id / 32));
  vec2 size = vec2(textureSize(uSignAtlas, 0)) / 64.0;
  return textureGrad(uSignAtlas, (cell + clamp(c, 0.02, 0.98)) / size, dx / size, dy / size).r;
}

vec3 signPanel(vec2 uv, float code, float look, float T, out float glow) {
  int id = int(code + 0.5);
  bool horiz = id >= 1024;
  int word = id % 1024;
  int lk = int(look + 0.5) - 16;
  int form = lk % 16;
  float n = float((lk / 16) % 8 + 1);
  vec3 hue = SIGN_PAL[min(lk / 128, 14)];
  float luma = dot(hue, vec3(0.30, 0.59, 0.11));
  glow = 1.0;
  float run = horiz ? uv.x * n : (1.0 - uv.y) * n;
  float across = horiz ? 1.0 - uv.y : uv.x;
  vec2 gC = horiz ? vec2(run, across) : vec2(across, run);
  vec2 dx = dFdx(gC), dy = dFdy(gC);
  float px = max(length(vec2(dFdx(across), dFdy(across))), 0.004);

  if (form == 15) {
    // Animated video wall: drifting gradient, sweeping rings, equaliser bars and the brand name
    vec3 hue2 = SIGN_PAL[(lk / 128 + 1 + (word & 1)) % 6];
    float sc = floor(T / 7.0 + float(word) * 0.37);
    float mode = mod(sc + float(word), 3.0);
    vec2 q = uv - 0.5;
    vec3 img = mix(hue, hue2, 0.5 + 0.5 * sin(uv.y * 3.0 + uv.x * 1.7 + T * 0.6 + float(word)));
    if (mode < 0.5) {
      float r = length(q * vec2(1.0, 1.5));
      img *= 0.25 + 1.1 * smoothstep(0.30, 0.0, abs(fract(r * 3.0 - T * 0.35) - 0.5));
    } else if (mode < 1.5) {
      float b = floor(uv.x * 12.0);
      float hgt = 0.25 + 0.55 * abs(sin(T * (1.1 + fract(b * 0.37)) + b * 1.9));
      img *= 0.22 + 1.1 * step(uv.y, hgt) * step(0.18, fract(uv.x * 12.0));
    } else {
      img *= 0.30 + 0.9 * smoothstep(0.45, 0.55, 0.5 + 0.5 * sin((q.x + q.y) * 16.0 - T * 1.5));
    }
    vec2 tUv = vec2(uv.x * n, (0.62 - uv.y) * 4.2);
    vec2 tx = dFdx(tUv), ty = dFdy(tUv);
    if (tUv.y > 0.0 && tUv.y < 1.0) img = mix(img * 0.35, vec3(1.6), signGlyph(min(tUv.x, n - 0.01), tUv.y, true, n, word, tx, ty));
    float detail = 1.0 - smoothstep(0.003, 0.012, fwidth(uv.y));
    return img * mix(1.0, 0.80 + 0.35 * step(0.35, fract(uv.y * 90.0)), detail);
  }

  vec2 ends = vec2(min(run, n - run), min(across, 1.0 - across));
  float e = min(ends.x, ends.y);
  float buzz = 0.95 + 0.05 * sin(T * 13.0 + float(word) * 2.1);
  if (form == 11) {
    // Dot matrix: the text runs past
    float at = mod(run + T * 0.9 + float(word), n + 1.5);
    vec2 dots = vec2(signLetter(word, 0) >= 32768 ? 10.0 : 15.0, 15.0);
    vec2 d = vec2(at, across) * dots;
    vec2 k = (floor(d) + 0.5) / dots;
    float g = k.x < n ? signGlyph(k.x, k.y, horiz, n, word, dx, dy) : 0.0;
    float dot_ = mix(0.62, smoothstep(0.48, 0.30, length(fract(d) - 0.5)), 1.0 - smoothstep(0.02, 0.07, px));
    vec3 led = luma < 0.35 ? vec3(1.0, 0.50, 0.08) : hue;
    return vec3(0.015) + led * (0.05 + 2.3 * smoothstep(0.35, 0.6, g)) * dot_;
  }

  float g = signGlyph(run, across, horiz, n, word, dx, dy);
  // Deep colours need help to shine
  vec3 lamp = hue / max(max(hue.r, max(hue.g, hue.b)), 1e-3);
  if (form == 1) return mix(hue * mix(1.5, 0.9, smoothstep(0.1, 0.5, luma)) + 0.01, luma > 0.62 ? vec3(0.10, 0.05, 0.03) : vec3(1.9, 1.86, 1.8), g) * buzz;
  if (form == 2) {
    float line = smoothstep(0.03 - px, 0.03, e) * (1.0 - smoothstep(0.065, 0.065 + px, e));
    return mix(vec3(1.35, 1.32, 1.24), hue * mix(0.9, 0.55, smoothstep(0.4, 0.8, luma)), max(g, line)) * buzz;
  }
  if (form == 3) {
    // Timber with painted letters, a lamp over it at night
    glow = 0.16;
    float plank = floor(across * 5.0);
    float grain = 0.80 + 0.14 * fract(sin(plank * 12.9 + float(word)) * 43.7) + 0.10 * sin(run * 9.0 + sin(across * 40.0 + plank) * 1.4);
    vec3 wood = (word % 3 == 0) ? vec3(0.62, 0.48, 0.31) : mix(vec3(0.24, 0.13, 0.07), hue * 0.45, 0.45);
    vec3 ink = (word % 3 == 0) ? mix(vec3(0.05), hue * 0.45, 0.4) : vec3(0.92, 0.86, 0.70);
    float frame = 1.0 - smoothstep(0.05, 0.05 + px, e);
    return mix(wood * grain, ink, max(g, frame * 0.6));
  }
  if (form == 4) {
    glow = 0.20;
    vec3 plate = mix(vec3(0.20, 0.21, 0.23), hue * 0.45, 0.35) * (0.85 + 0.30 * (1.0 - across) + 0.04 * sin(across * 230.0) * step(px, 0.02));
    float g2 = signGlyph(run + (horiz ? 0.03 : 0.0), across + (horiz ? 0.03 : 0.0), horiz, n, word, dx, dy);
    vec3 metal = (word & 1) == 0 ? vec3(0.92, 0.72, 0.34) : vec3(0.88, 0.89, 0.90);
    return mix(plate * (1.0 - 0.5 * max(g2 - g, 0.0)), metal, g);
  }
  if (form == 5) {
    float band = max(1.0 - smoothstep(0.10, 0.10 + px, 1.0 - across), 1.0 - smoothstep(0.05, 0.05 + px, across));
    return mix(vec3(1.25, 1.26, 1.24), mix(hue * 0.95, hue * 0.35, g * (1.0 - band)), max(g, band));
  }
  if (form == 6) {
    float edge = 1.0 - smoothstep(0.13, 0.13 + px, ends.y);
    float st = mix(step(0.5, fract(run * 3.0)), 0.5, smoothstep(0.05, 0.20, px));
    vec3 c = mix(hue * 0.85 + 0.01, luma > 0.62 ? vec3(0.30, 0.04, 0.03) : vec3(1.6, 1.55, 1.45), g);
    return mix(c, mix(vec3(1.35), hue, st), edge);
  }
  if (form == 7) {
    glow = 0.12;
    float sway = 0.02 * sin(T * 1.7 + run * 2.0) * across;
    float slit = abs(run + sway - floor(run + sway + 0.5));
    if (across > 0.30 && slit < 0.018 && e > 0.02) discard;
    vec3 cloth = (word & 1) == 0 ? mix(hue * 0.6, vec3(0.05, 0.08, 0.22), 0.35) : hue * 0.62;
    if (luma > 0.62) cloth = vec3(0.42, 0.06, 0.05);
    cloth *= 0.86 + 0.16 * sin(run * 12.0 + T * 0.8);
    return mix(cloth, vec3(0.92, 0.90, 0.84), g);
  }
  if (form == 8) {
    float r = length(uv - 0.5) * 2.0;
    if (r > 1.0) discard;
    bool pale = (word & 1) == 0;
    vec3 c = pale ? mix(vec3(1.35, 1.32, 1.24), hue * 0.7, g) : mix(hue * 0.95, vec3(1.7, 1.66, 1.6), g);
    return mix(c, pale ? hue : vec3(1.4), smoothstep(0.84, 0.84 + px * 2.0, r) * (1.0 - smoothstep(0.93, 0.93 + px * 2.0, r)));
  }
  if (form == 9) {
    // Bulbs running round the edge
    bool along = ends.y < ends.x;
    float s = (along ? run : across) * 6.0;
    vec2 q = vec2(fract(s) - 0.5, (e - 0.07) * 6.0);
    float on = 0.25 + 0.75 * step(0.34, fract(floor(s) / 3.0 + floor(T * 5.0) / 3.0 + 0.01));
    float bulb = mix(smoothstep(0.36, 0.20, length(q)), 0.35 * step(e, 0.14), smoothstep(0.03, 0.10, px));
    return hue * 0.16 + vec3(1.0, 0.80, 0.42) * bulb * on * 2.4 + mix(lamp, vec3(1.0, 0.95, 0.85), 0.55) * g * 1.7;
  }
  if (form == 10) {
    if (g < mix(0.42, 0.14, smoothstep(0.04, 0.35, px))) discard;
    return mix(lamp, vec3(1.0), 0.30) * 1.5 * buzz;
  }
  // Open neon tube on black; a few have a failing one
  if (word % 17 == 6) buzz *= (fract(sin(floor(T * 9.0) * 12.9898) * 43758.5) > 0.12) ? 1.0 : 0.35;
  float border = smoothstep(0.035 - px, 0.035, e) * (1.0 - smoothstep(0.075, 0.075 + px, e));
  return lamp * 0.10 + (mix(lamp, vec3(1.0), 0.42) * g * 2.1 + lamp * border * 1.7) * buzz;
}
"#;

/// 1-Draw-Call Batched 3D Streetscape Props Fragment Shader:

/// - PBR shading + sun shadows for galvanized masts, guardrails, blue/green guide signs, benches & hydrants
/// - Live GPU-animated 16-second orthogonal Red/Yellow/Green traffic lights (`emis 2..7`)
/// - Illuminated warm streetlamps & colorful neon commercial shop signs (`emis 1.0`) blooming at dusk/night!
pub fn prop_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nuniform sampler2D uSignAtlas;\nin vec4 vColEmis;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vFarAlpha;\n\
         out vec4 fragColor;\n{SIGN_GLSL}\n{}\n{}\n{}\n{}",
        town_shaders::either(town_shaders::PATTERN_GLSL, ""),
        town_shaders::either(town_shaders::ROOM_GLSL, ""),
        town_shaders::either(town_shaders::BOUNCE_GLSL, ""),
        r#"
void main() {
  if (vFarAlpha < 0.01) discard;
  if (vFarAlpha < 0.995) {
    float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    if (dither >= vFarAlpha) discard;
  }

  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 sunDir = uSunDirInt.xyz;
  float sunH = dot(uPlanetUpTime.xyz, sunDir);
  float night = smoothstep(0.16, -0.06, sunH);

  vec3 baseCol = vColEmis.rgb;
  float emisFlag = vColEmis.a;
/*PANE*/  vec3 albedo = baseCol;
  vec3 emissive = vec3(0.0);
  float specStr = 0.22;
  float specPow = 28.0;

  if (emisFlag > 14.5) {
    float glow;
    vec3 lit = signPanel(baseCol.rg, baseCol.b, emisFlag, uPlanetUpTime.w, glow);
    albedo = glow > 0.5 ? clamp(lit * 0.22, 0.0, 0.7) + 0.02 : lit;
    emissive = lit * glow * mix(0.22, 1.55, night);
    specStr = 0.3;
    specPow = 48.0;
  } else if (emisFlag > 13.5) {
    // Glowing Japanese Beverage Vending Machine (`自動販売機`) Illuminated Drink Showcase!
    vec3 dpP = vWorld + uOriginModMobile.xyz;
    vec3 absN = abs(N);
    vec2 fUv = (absN.x > absN.z) ? vec2(dpP.z, dpP.y) : vec2(dpP.x, dpP.y);
    // 3 shelves of colorful miniature drink cans + cool-white LED shelf light strips
    float shelfY = fract(fUv.y * 3.6);
    float canX = fract(fUv.x * 7.5);
    float canId = floor(fUv.x * 7.5) + floor(fUv.y * 3.6) * 13.0;
    float cRnd = fract(sin(canId * 43.17) * 43758.5453);
    vec3 canCol = (cRnd < 0.22) ? vec3(0.92, 0.16, 0.14)
                : ((cRnd < 0.44) ? vec3(0.14, 0.76, 0.36)
                : ((cRnd < 0.66) ? vec3(0.12, 0.56, 0.98)
                : ((cRnd < 0.84) ? vec3(0.98, 0.72, 0.12) : vec3(0.94, 0.96, 0.98))));
    float isCan = step(0.16, canX) * step(canX, 0.84) * step(0.24, shelfY) * step(shelfY, 0.86);
    float isShelfBar = step(shelfY, 0.14);
    vec3 showcase = mix(vec3(0.86, 0.94, 1.0), canCol, isCan * 0.85);
    showcase = mix(showcase, vec3(0.18, 0.22, 0.28), isShelfBar);
    albedo = showcase;
    emissive = showcase * mix(0.45, 2.35, night) * (1.0 - 0.75 * isShelfBar);
    specStr = 0.55;
    specPow = 48.0;
  } else if (emisFlag > 12.5) {
    // Ribbed Japanese Akachochin Paper Lantern (`赤提灯`): bamboo ribs + warm incandescent paper core!
    vec3 dpL = vWorld + uOriginModMobile.xyz;
    float tallL = dot(dpL, uPlanetUpTime.xyz);
    float rib = smoothstep(0.12, 0.52, abs(sin(tallL * 62.0)));
    float band = 0.78 + 0.28 * sin(tallL * 9.0);
    // Subtle dark brush-ink kanji stripe down front center of paper lantern
    float ink = 0.0;
    vec3 paperCol = baseCol * mix(0.32, 1.08, rib) * (1.0 - 0.52 * ink);
    albedo = paperCol;
    // Calibrated rich crimson/amber glow — stays deeply saturated instead of clipping white!
    emissive = paperCol * band * mix(0.28, 2.65, night);
  } else if (emisFlag > 11.5) {
    // Procedural Tokyo / Hong Kong Neon Signboard (`ネオン看板`): dark enamel backing + bright neon border tube + kanji strokes!
    vec3 dpS = vWorld + uOriginModMobile.xyz;
    vec3 absN = abs(N);
    vec2 sUv = (absN.y > 0.65) ? dpS.xz : ((absN.x > absN.z) ? vec2(dpS.z, dpS.y) : vec2(dpS.x, dpS.y));
    vec2 cell = floor(sUv * vec2(2.4, 2.1));
    vec2 loc = fract(sUv * vec2(2.4, 2.1));
    float h1 = fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453);
    float h2 = fract(sin(dot(cell, vec2(269.5, 183.3))) * 43758.5453);
    // Crisp multi-stroke calligraphic kanji / katakana neon tube bars
    float strokeH1 = step(abs(loc.y - (0.28 + 0.44 * h1)), 0.095) * step(0.14, loc.x) * step(loc.x, 0.86);
    float strokeV1 = step(abs(loc.x - (0.26 + 0.48 * h2)), 0.095) * step(0.12, loc.y) * step(loc.y, 0.88);
    float strokeH2 = step(abs(loc.y - (0.16 + 0.66 * h2)), 0.075) * step(0.20, loc.x) * step(loc.x, 0.80) * step(0.28, h1);
    float strokeV2 = step(abs(loc.x - (0.18 + 0.64 * h1)), 0.075) * step(0.22, loc.y) * step(loc.y, 0.78) * step(0.42, h2);
    float glyph = clamp(strokeH1 + strokeV1 + strokeH2 + strokeV2, 0.0, 1.0);
    // Glowing outer neon border frame + crisp graphic contrast
    vec2 rimUv = fract(sUv * 0.65);
    float border = 1.0 - smoothstep(0.03, 0.07, min(min(rimUv.x, 1.0 - rimUv.x), min(rimUv.y, 1.0 - rimUv.y)));
    float tube = clamp(glyph + border * 0.75, 0.0, 1.0);
    float buzz = 0.94 + 0.06 * sin(uPlanetUpTime.w * 11.0 + floor(dpS.x * 0.3) * 4.7);
    vec3 enamelBack = baseCol * 0.14 + vec3(0.03, 0.035, 0.045);
    vec3 neonCore = mix(baseCol, vec3(1.0, 0.97, 0.92), 0.24 * glyph);
    albedo = mix(enamelBack, neonCore, tube);
    emissive = mix(baseCol * 0.08, neonCore * buzz, tube) * mix(0.36, 2.95, night);
    specStr = 0.48;
    specPow = 42.0;
  } else if (emisFlag > 9.5) {
    // Alternating Flashing Red Railroad Crossing Warning Lamps (`踏切警報灯`: 10.0 = Left, 11.0 = Right!)
    float phase = (emisFlag > 10.5) ? 3.14159265 : 0.0;
    float on = step(0.0, sin(uPlanetUpTime.w * 7.2 + phase));
    albedo = baseCol * mix(0.18, 0.65, on);
    emissive = baseCol * on * (3.6 + 6.5 * night);
  } else if (emisFlag > 8.5) {
    // Iconic Landmark Illumination: Eiffel Tower champagne-gold sparkle, Ferris wheel neon, lighthouse beacon, flare!
    float shimmer = 0.78 + 0.32 * sin(uPlanetUpTime.w * 2.4 + vWorld.x * 0.09 + vWorld.y * 0.14);
    albedo = baseCol;
    emissive = baseCol * (0.45 + 7.5 * shimmer * night);
  } else if (emisFlag > 7.5) {
    // Blinking Red Aviation Obstruction Beacon (smokestacks, Eiffel/Tokyo towers, gantry cranes, ATC, wind turbines!)
    float blink = smoothstep(0.22, 0.78, 0.5 + 0.5 * sin(uPlanetUpTime.w * 3.6 + vWorld.x * 0.03));
    albedo = baseCol * 0.55;
    emissive = baseCol * (0.45 + 11.5 * blink * (0.28 + 0.72 * night));
  } else if (emisFlag > 1.5) {
    // Live 16-second orthogonal Traffic Light cycle (`2/3/4` = Phase-0 R/Y/G, `5/6/7` = Phase-1 R/Y/G)!
    int sigId = int(floor(emisFlag + 0.5));
    float cyc = fract(uPlanetUpTime.w / 32.0);
    bool isLit = false;
    if (sigId == 4) {
      isLit = cyc < 0.42;
    } else if (sigId == 3) {
      isLit = (cyc >= 0.42 && cyc < 0.50);
    } else if (sigId == 2) {
      isLit = cyc >= 0.50;
    } else if (sigId == 5) {
      isLit = cyc < 0.50;
    } else if (sigId == 7) {
      isLit = (cyc >= 0.50 && cyc < 0.92);
    } else if (sigId == 6) {
      isLit = cyc >= 0.92;
    }
    if (isLit) {
      albedo = baseCol * 0.45;
      emissive = baseCol * (2.6 + 2.4 * night);
    } else {
      // Strictly dark charcoal unlit lens so ONLY the single active signal glows!
      albedo = vec3(0.032, 0.036, 0.042);
      specStr = 0.42;
      specPow = 64.0;
    }
  } else if (emisFlag > 0.5) {
    // Illuminated warm streetlamps & storefront windows (calibrated to never clip white at noon!)
    albedo = baseCol;
    emissive = baseCol * (0.24 + 3.8 * night);
  } else if (emisFlag > 0.05) {
    // Softly glowing shoji doors & apartment windows (`0.12..0.56`)
    albedo = baseCol;
    emissive = baseCol * emisFlag * (0.14 + 2.4 * night);
  }

/*PROP*/
  float ndl = max(dot(N, sunDir), 0.0);
  float camDist = distance(uCamPosAlt.xyz, vWorld);
  float sunVis = (ndl > 0.001 && camDist < 1200.0) ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), specPow) * specStr * ndl * sunVis;
  vec3 cityDirect = (night > 0.005 && camDist < 320.0) ? evalCityLights(vWorld, N, V, 0.55, albedo) : vec3(0.0);
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky) + vSunLit * spec + cityDirect + emissive;
/*SHINE*/
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
        .replace("/*PANE*/", town_shaders::either(town_shaders::PANE_GLSL, ""))
        .replace("/*PROP*/", town_shaders::either(town_shaders::PROP_GLSL, ""))
        .replace("/*SHINE*/", town_shaders::either("  if (emisFlag < 0.5) { ndl = max(dot(face, sunDir), 0.0); col = albedo * (vSunLit * ndl * sunVis + vAmbSky * vec3(0.96, 0.92, 0.86) * (0.66 + 0.34 * dot(N, upP)) + offTheStreet(N, upP, sunDir, vSunLit)) + vSunLit * gleam(face, V, sunDir, pRough, pShine) * sunVis + pMirror + cityDirect + emissive; }\n/*SHOP*/", ""))
        .replace("/*SHOP*/", town_shaders::SHOP_GLSL)
    )
}

/// Physical Low-Res Volumetric Cumulus + High-Altitude Wind-Streaked Cirrus Pass
/// (3-lobe Henyey-Greenstein silver linings + Monte-Carlo multi-scattering from `lightweightvk_ai`).
pub fn structure_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec4 aColEmis;\n\
         {FRAME_UBO_GLSL}\n\
         uniform vec3 uCellOffset;\nuniform mat3 uAxes;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vLocal;\nout vec3 vLocalN;\nout vec3 vCol;\nflat out float vMat;\n{}",
        r#"
void main() {
  vec3 pos = aPos, nor = aNormal;
  vMat = aColEmis.a;
  if (vMat < -0.5) {
    // Drifts around the middle of a ruin
    vMat = -vMat;
    vec3 up = uAxes[1];
    float a = uPlanetUpTime.w * 0.06, c = cos(a), s = sin(a);
    pos = pos * c + cross(up, pos) * s + up * (dot(up, pos) * (1.0 - c) + 0.8 * sin(uPlanetUpTime.w * 0.5));
    nor = nor * c + cross(up, nor) * s + up * dot(up, nor) * (1.0 - c);
  }
  vWorld = pos + uCellOffset;
  vNormal = nor;
  // Rows of uAxes are the structure's right / up / fwd
  vLocal = pos * uAxes;
  vLocalN = nor * uAxes;
  vCol = aColEmis.rgb;
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}
"#
    )
}

/// Space stations and lunar cities: no atmosphere, so light is the bare sun, planet shine and their own lamps.
pub fn structure_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         uniform sampler2D uSignAtlas;\nuniform mat3 uAxes;\n\
         uniform vec4 uStruct;\n\
         uniform vec4 uNeon;\nuniform vec4 uAir;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vLocal;\nin vec3 vLocalN;\nin vec3 vCol;\nflat in float vMat;\n\
         out vec4 fragColor;\n{MATERIAL_GLSL}\n{SIGN_GLSL}\n{}",
        r#"
// uStruct: x = 1 for a lunar city, y = bay half-length or radius of the city, z = sunlight reaching the site, w = night (0..1)
// uNeon:   rgb = signature colour, w = planet shine
float h21(vec2 p) {
  p = fract(p * vec2(0.1031, 0.1173));
  p += dot(p, p.yx + 33.33);
  return fract((p.x + p.y) * p.x);
}
// Box-filtered line of half-width w (in cells) at every integer
float gridLine(float x, float w) {
  float fw = max(fwidth(x), 1e-5);
  float d = abs(fract(x - 0.5) - 0.5);
  return clamp((w + fw * 0.5 - d) / fw, 0.0, 1.0) * min(1.0, 2.0 * w / fw + 0.15);
}
// Signs nobody can read: strokes on a small raster, one sign to each unit of g
float signs(vec2 g) {
  vec2 c = floor(g), f = fract(g);
  vec2 q = f * 4.0;
  vec2 k = floor(q);
  float w = clamp(max(fwidth(q.x), fwidth(q.y)), 0.02, 1.0);
  float r = h21(c + 0.5);
  if (r < 0.16) return 0.0;
  float on = 0.0;
  // Bars along the lines of the raster, each half of them there or not
  float vx = abs(q.x - 1.0), vy = abs(q.x - 3.0), hx = abs(q.y - (r < 0.5 ? 1.0 : 2.0)), hy = abs(q.y - 3.0);
  float inX = step(0.85, q.x) * step(q.x, 3.15), inY = step(0.6, q.y) * step(q.y, 3.4);
  float half1 = floor(q.y / 2.0), half2 = floor(q.x / 2.0);
  on = max(on, (1.0 - smoothstep(0.16, 0.16 + w, vx)) * inY * step(0.35, h21(c * 1.7 + half1)));
  on = max(on, (1.0 - smoothstep(0.16, 0.16 + w, vy)) * inY * step(0.45, h21(c * 2.3 + half1 + 4.0)));
  on = max(on, (1.0 - smoothstep(0.16, 0.16 + w, hx)) * inX * step(0.30, h21(c * 3.1 + half2 + 9.0)));
  on = max(on, (1.0 - smoothstep(0.16, 0.16 + w, hy)) * inX * step(0.55, h21(c * 4.3 + half2 + 15.0)));
  float dotR = length(q - vec2(2.0, 0.55 + 2.9 * step(0.5, fract(r * 7.0))));
  return max(on, (1.0 - smoothstep(0.26, 0.26 + w, dotR)) * step(0.6, fract(r * 13.0)));
}
// Smooth noise, 0..1
float soft2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1.0, 0.0)), f.x), mix(h21(i + vec2(0.0, 1.0)), h21(i + vec2(1.0, 1.0)), f.x), f.y);
}
// Slope of a plate towards its edge at every integer of x; w: width of the bevel in cells
float bevel(float x, float w) {
  float d = fract(x - 0.5) - 0.5;
  return (abs(d) < w) ? sign(d) * (1.0 - abs(d) / w) : 0.0;
}
// v1, v2: how much of the clumps and of the single blades can be told apart
vec3 lawn(vec2 q, float v1, float v2) {
  // Lawn: clumps, worn patches, clover, single blades close by
  float broad = soft2(q / 11.0) * 0.6 + soft2(q / 3.1) * 0.4;
  float clump = soft2(q / 0.55) * 0.6 + soft2(q / 0.19) * 0.4;
  float lean = soft2(q / 1.7) * 6.2831853;
  vec2 bd = vec2(cos(lean), sin(lean));
  float blade = soft2(vec2(dot(q, bd) / 0.012, dot(q, vec2(-bd.y, bd.x)) / 0.09));
  vec3 lush = vec3(0.045, 0.125, 0.030), dry = vec3(0.165, 0.175, 0.060);
  vec3 albedo = mix(lush, dry, smoothstep(0.35, 0.85, broad * 0.75 + 0.25 * mix(0.5, clump, v1)));
  albedo *= mix(1.0, 0.55 + 0.9 * clump, v1) * mix(1.0, 0.55 + 0.9 * blade, v2);
  float bare = smoothstep(0.80, 0.90, soft2(q / 4.3 + 70.0) + 0.15 * clump);
  albedo = mix(albedo, vec3(0.15, 0.115, 0.08) * (0.7 + 0.6 * clump), bare * 0.8);
  float daisy = step(0.90, h21(floor(q / 0.24) + 3.0)) * smoothstep(0.55, 0.75, soft2(q / 2.6 + 12.0));
  vec2 fc = fract(q / 0.24) - 0.5;
  albedo = mix(albedo, vec3(0.72, 0.70, 0.60), daisy * smoothstep(0.16, 0.10, length(fc)) * v2);
  return albedo;
}
float h31(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1173, 0.1259));
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}
// Smooth noise in space (w) and its slope
vec4 soft3(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  vec3 u = f * f * (3.0 - 2.0 * f), du = 6.0 * f * (1.0 - f);
  float a = h31(i), b = h31(i + vec3(1.0, 0.0, 0.0)), c = h31(i + vec3(0.0, 1.0, 0.0)), d = h31(i + vec3(1.0, 1.0, 0.0));
  float e = h31(i + vec3(0.0, 0.0, 1.0)), f1 = h31(i + vec3(1.0, 0.0, 1.0)), g = h31(i + vec3(0.0, 1.0, 1.0)), h = h31(i + vec3(1.0, 1.0, 1.0));
  float k1 = b - a, k2 = c - a, k3 = e - a, k4 = a - b - c + d, k5 = a - c - e + g, k6 = a - b - e + f1, k7 = -a + b + c - d + e - f1 - g + h;
  return vec4(du * vec3(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x, k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y),
              a + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z);
}
// Bowl struck into the rock: slope (xyz) and shade (w); one at most in each cell of space
vec4 bowl(vec3 q) {
  vec3 i = floor(q);
  float r = 0.12 + 0.20 * h31(i + 3.0);
  vec3 o = fract(q) - (0.5 + 0.34 * (vec3(h31(i + 7.0), h31(i + 13.0), h31(i + 19.0)) - 0.5));
  float d = length(o) / r;
  if (d > 1.35 || h31(i + 29.0) < 0.35) return vec4(0.0);
  float s = d < 1.0 ? d * (1.0 - smoothstep(0.80, 1.0, d) * 1.6) : -0.6 * (1.0 - smoothstep(1.0, 1.35, d));
  return vec4(o / max(length(o), 1e-4) * s, d < 1.0 ? 1.0 - d : 0.0);
}
const float BAY_W = 62.0;
const float BAY_H = 52.0;

// What wet planks and the canals see: three rows of lanterns under the roof
vec3 bayReflection(vec3 p, vec3 r, float blur) {
  if (r.y < 0.02) return vec3(0.0);
  vec3 q = p + r * ((BAY_H - p.y) / r.y);
  float x = min(abs(q.x), abs(abs(q.x) - 24.0));
  float z = abs(fract(q.z / 40.0) - 0.5) * 40.0;
  float w = 2.2 + blur * 4.0;
  return uNeon.rgb * exp(-(x * x + min(z * z, 90.0) * 0.6) / (w * w)) * smoothstep(uStruct.y, uStruct.y - 12.0, abs(q.z)) * 1.6;
}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 n = normalize(vLocalN);
  vec3 p = vLocal;
  vec3 sunDir = uSunDirInt.xyz;
  float dist = distance(uCamPosAlt.xyz, vWorld);
  float T = uPlanetUpTime.w;
  bool city = uStruct.x > 0.5;
  // Works of those who were here before us; uStruct.y = 2 once the player has found this one
  bool ruin = uStruct.x > 1.5;
  float night = uStruct.w;
  float beat = ruin ? (0.68 + 0.32 * sin(T * 0.8 + p.y * 0.07 - length(p.xz) * 0.035)) * (0.55 + 0.45 * (uStruct.y - 1.0)) : 1.0;
  int m = int(vMat + 0.5);

  if (m == 2) {
    // Lamps: dim a little by day so they never wash out sunlit plating
    fragColor = vec4(vCol * mix(city ? 0.8 : 1.6, 2.4, night) * (0.35 + 0.65 * beat), 1.0);
    return;
  }
  if (m == 8) {
    float blink = smoothstep(0.55, 0.95, 0.5 + 0.5 * sin(T * 3.2 + p.x * 0.05 + p.z * 0.03));
    fragColor = vec4(vCol * (0.4 + 9.0 * blink), 1.0);
    return;
  }
  if (m >= 16) {
    float glow;
    fragColor = vec4(signPanel(vCol.rg, vCol.b, vMat, T, glow), 1.0);
    return;
  }

  vec3 albedo = vCol;
  bool foliage = m == 10 && vMat > 10.4;
  vec3 leafTone = vec3(1.0);
  if (foliage) {
    // Leaves cut out of the sheets: long grains strewn in space, the nearest one is seen
    bool needle = vMat > 10.455;
    vec3 q = p / (needle ? 0.15 : 0.21);
    float px = length(fwidth(q));
    float fine = 1.0 - smoothstep(0.45, 1.6, px);
    float best = 9.0, id = 0.5, rib = 0.0;
    // The leaves lie in the sheet they are cut from
    vec3 flat0 = cross(dFdx(q), dFdy(q));
    vec3 g = flat0 / max(length(flat0), 1e-9);
    if (fine > 0.0) {
      vec3 base = floor(q - 0.5);
      for (int i = 0; i < 8; i++) {
        vec3 c = base + vec3(float(i & 1), float((i >> 1) & 1), float((i >> 2) & 1));
        float h = h31(c);
        vec3 d = q - c - 0.5 - 0.42 * (vec3(h31(c + 7.0), h31(c + 13.0), h) - 0.5);
        float turn = h31(c + 19.0) * 6.2831853;
        d -= g * dot(d, g) * 0.6;
        vec3 ax = vec3(cos(turn), needle ? -0.35 : -0.7 * h, sin(turn));
        ax -= g * dot(ax, g);
        ax /= max(length(ax), 1e-3);
        float along = dot(d, ax);
        // Two arcs that meet in points
        float across = sqrt(max(dot(d, d) - along * along, 0.0));
        float e = along * along / 0.42 + across / (needle ? 0.13 : 0.25);
        if (e < best) { best = e; id = h; rib = across; }
      }
    }
    float lump = soft3(p / 0.85).w;
    float rim = vCol.r + 0.30 * (soft3(p / 0.31 + 5.0).w - 0.5) + 0.35 * (id - 0.5) * fine;
    if (rim > 0.84 || mix(0.0, best, fine) + (0.5 - lump) * mix(2.6, 0.9, fine) > mix(0.42, 1.0, fine)) discard;
    albedo = vec3(0.29 * vCol.g, vCol.gb);
    leafTone = mix(vec3(0.92), vec3(0.72 + 0.60 * id, 0.70 + 0.56 * id, 0.72 + 0.3 * id), fine) * (0.72 + 0.5 * lump) * (1.0 - 0.22 * fine * smoothstep(0.5, 1.0, best)) * (1.0 + (needle ? 0.0 : 0.28) * fine * (1.0 - smoothstep(0.015, 0.05 + px, rib)));
  }

  float ndl = max(dot(N, sunDir), 0.0);
  float seen = uStruct.z;
  // Inside the cylinder stations, lit by the line along their axis
  bool lined = !city && abs(vMat - float(m) - 0.0625) < 0.02;
  if (lined) seen *= 0.12;
  if (city && ndl * seen > 0.0) seen *= sampleSunShadow(vWorld, N, sunDir);
  float sun = ndl * seen;
  // uAir: light of the sky over a spaceport on the Earth
  vec3 shine = vec3(uNeon.w * (0.5 - 0.5 * n.y) + 0.004) + uAir.rgb * (0.62 + 0.38 * n.y);
  // Floodlights of the port after dark
  if (lined) shine = vec3(0.86, 0.79, 0.66);
  if (city && (abs(vMat - 11.0625) < 0.02 || abs(vMat - 11.375) < 0.02)) shine += vec3(0.62, 0.57, 0.48) * (0.62 - 0.30 * n.y + 0.25 * dot(normalize(vec3(n.x, 0.0, n.z) + 1e-4), vec3(0.6, 0.0, 0.8)));
  shine += uAir.w * night * vec3(0.30, 0.27, 0.22) * (0.70 + 0.30 * n.y) * smoothstep(210.0, 60.0, length(p.xz));
  vec3 glow = vec3(0.0);
  float gloss = 0.15;
  bool plated = false;
  vec2 uv = (abs(n.y) > 0.7) ? p.xz : ((abs(n.x) > abs(n.z)) ? p.zy : p.xy);

  if (abs(vMat - 5.5) < 0.2) {
    // Crystal: light caught inside, bright along the edges of sight
    float fr = pow(1.0 - abs(dot(N, V)), 2.5);
    vec3 vl = normalize(V * uAxes);
    float vein = h21(floor((p + vl * 1.7) / 1.3).xz + floor(p.y / 2.1));
    vec3 c = albedo * (sun * 1.0 + shine) * (0.55 + 0.45 * vein);
    c += mix(albedo, uNeon.rgb, 0.5) * (0.10 + 0.55 * fr + 0.25 * vein * vein) * beat * mix(0.55, 1.5, night);
    c += vec3(1.3) * pow(max(dot(reflect(-sunDir, N), V), 0.0), 90.0) * uStruct.z;
    fragColor = vec4(c, 1.0);
    return;
  }
  if (ruin && (m == 15 || m == 1)) {
    // Courses of enormous stones that no knife fits between, with lines of writing that still shine
    vec2 q = uv / vec2(3.4, 1.7);
    q.x += 0.5 * mod(floor(q.y), 2.0) + 0.37 * h21(vec2(floor(q.y), 2.0));
    float fine = 1.0 - smoothstep(0.25, 1.1, fwidth(q.x) + fwidth(q.y));
    float tone = mix(0.5, h21(floor(q)), fine);
    float wear = h21(floor(uv / 0.35));
    float close = 1.0 - smoothstep(0.3, 1.5, fwidth(uv.x) * 3.0 + fwidth(uv.y) * 3.0);
    albedo *= (0.78 + 0.34 * tone) * (1.0 - 0.55 * fine * max(gridLine(q.x, 0.010), gridLine(q.y, 0.018))) * (1.0 + (wear - 0.5) * 0.16 * close);
    // Washed out near the ground
    albedo *= 0.80 + 0.20 * smoothstep(0.0, 7.0, p.y);
    float lines = 0.0;
    if (abs(n.y) < 0.86) {
      vec2 g = uv / 1.15;
      float row = floor(g.y);
      float band = step(mod(row, 9.0), 1.5) * step(0.35, h21(vec2(floor(row / 9.0), floor(g.x / 23.0))));
      float v = 1.0 - smoothstep(0.12, 0.7, max(fwidth(g.x), fwidth(g.y)));
      lines = band * mix(0.16, signs(g), v);
      // Fine channels run up from band to band
      vec2 e = vec2(uv.x / 6.9, uv.y / 10.35);
      lines = max(lines, gridLine(e.x, 0.006) * step(0.62, h21(floor(e + vec2(0.5, 0.0)))) * 0.8);
    } else {
      float r = length(p.xz);
      lines = gridLine(r / 9.0, 0.006) * step(0.5, h21(vec2(floor(r / 9.0 + 0.5), floor(atan(p.x, p.z) * 5.0)))) * 0.8;
    }
    vec3 fill = m == 1 ? vec3(0.07, 0.075, 0.09) + uNeon.rgb * 0.16 * beat : vec3(0.02, 0.022, 0.03);
    vec3 c = albedo * (sun * 1.44 + shine * (m == 1 ? 0.35 : 1.0) + fill) + uNeon.rgb * lines * beat * mix(0.75, 1.9, m == 1 ? 0.7 : night);
    fragColor = vec4(c, 1.0);
    return;
  }
  if (m >= 12 && m <= 14) {
    // In a lit room: warm lamps under the ceiling, corners a little darker
    if (m == 13) {
      vec2 q = uv / vec2(0.17, 0.24);
      float fine = 1.0 - smoothstep(0.4, 1.4, fwidth(q.x) + fwidth(q.y));
      float r = h21(floor(q) + 3.0);
      vec3 hue = 0.42 + 0.36 * cos(6.2831853 * (r + vec3(0.0, 0.36, 0.68)));
      vec2 f = abs(fract(q) - 0.5);
      albedo = mix(vec3(0.40, 0.36, 0.31), hue * (1.0 - 0.6 * smoothstep(0.40, 0.47, max(f.x, f.y))), fine);
    } else if (m == 14 && n.y > 0.7) {
      bool plank = vCol.r > vCol.b * 1.6;
      vec2 q = plank ? vec2(p.x / 0.16, p.z / 1.9 + 0.37 * floor(p.x / 0.16)) : p.xz / 0.9;
      float fine = 1.0 - smoothstep(0.3, 1.2, fwidth(q.x) + fwidth(q.y));
      albedo *= mix(1.0, (0.84 + 0.30 * h21(floor(q))) * (1.0 - 0.4 * max(gridLine(q.x, 0.02), gridLine(q.y, 0.008))), fine);
    }
    vec3 lamp = vec3(0.86, 0.77, 0.64) * (0.66 + 0.26 * n.y + 0.08 * abs(n.x));
    fragColor = vec4(albedo * (lamp + shine * 0.3 + sun * 0.25), 1.0);
    return;
  }
  if (vMat > 1.1 && vMat < 1.4) {
    // Basin: tiles below, slow rings on the water, the light of the lamps in it
    float px = length(fwidth(p.xz));
    float v = 1.0 - smoothstep(0.05, 0.5, px);
    vec3 vl = normalize(V * uAxes);
    vec2 sl = vec2(0.0);
    for (int i = 0; i < 4; i++) {
      float fi = float(i);
      vec2 d = vec2(cos(fi * 2.4 + 0.6), sin(fi * 2.4 + 0.6));
      sl += d * cos(dot(p.xz, d) * (3.0 + 2.3 * fi) + T * (1.1 + 0.35 * fi)) * 0.035;
    }
    vec3 wn = normalize(vec3(sl.x * v, 1.0, sl.y * v));
    vec3 wnW = uAxes * wn;
    vec2 q = (p.xz - vl.xz / max(vl.y, 0.25) * 0.35 + sl * 1.2) / 0.45;
    float tile = mix(0.75, (0.72 + 0.4 * h21(floor(q))) * (1.0 - 0.5 * max(gridLine(q.x, 0.03), gridLine(q.y, 0.03))), v);
    float net = pow(1.0 - abs(sin(p.x * 2.1 + sl.x * 30.0 + T * 0.6) * sin(p.z * 2.3 + sl.y * 30.0 - T * 0.5)), 6.0);
    vec3 c = mix(vec3(0.20, 0.42, 0.46), vCol, 0.45) * tile * (sun * 0.9 + 0.30 + 0.25 * net * v);
    float fr = 0.03 + 0.97 * pow(1.0 - clamp(dot(vl, wn), 0.0, 1.0), 5.0);
    vec3 rl = reflect(-V, wnW);
    c = mix(c, vec3(0.05, 0.055, 0.07) + uNeon.rgb * 0.05, fr) + vec3(1.6, 1.5, 1.3) * pow(max(dot(rl, sunDir), 0.0), 220.0) * seen;
    fragColor = vec4(c, 1.0);
    return;
  }
  if (m == 1 && city && n.y > 0.7 && max(vCol.r, vCol.g) > 0.09) {
    float px = max(length(fwidth(p.xz)), 0.001);
    float v1 = 1.0 - smoothstep(0.10, 0.9, px), v2 = 1.0 - smoothstep(0.012, 0.09, px);
    if (vCol.g > vCol.r * 1.6) {
      albedo = lawn(p.xz, v1, v2);
    } else {
      // Stones laid in courses, sand between them
      vec2 q = p.xz / vec2(0.62, 0.31);
      q.x += 0.5 * mod(floor(q.y), 2.0);
      float tone = mix(0.5, h21(floor(q) + 13.0), v1);
      float joint = max(gridLine(q.x, 0.022), gridLine(q.y, 0.040));
      float worn = soft2(p.xz / 5.0) * 0.6 + soft2(p.xz / 0.8) * 0.4;
      albedo *= (0.66 + 0.30 * tone) * (0.80 + 0.35 * worn) * (1.0 - 0.42 * joint * v1);
      albedo *= mix(1.0, 0.82 + 0.36 * soft2(p.xz / 0.035), v2);
      vec2 b = vec2(bevel(q.x, 0.05), bevel(q.y, 0.10)) * v2;
      N = normalize(N + (uAxes * vec3(b.x, 0.0, b.y)) * 0.4);
      sun = max(dot(N, sunDir), 0.0) * seen;
    }
    fragColor = vec4(albedo * (vec3(0.50, 0.52, 0.48) + sun * 1.3 + shine), 1.0);
    return;
  }
  if (m == 1) {
    // Bay interior: closed to the sun, lit by its own strips
    vec3 lit;
    bool inside = !city && abs(p.z) < uStruct.y && abs(p.x) < BAY_W + 1.0;
    float open = city ? 1.0 : smoothstep(uStruct.y - 25.0, uStruct.y + 10.0, abs(p.z));
    bool water = vCol.b > vCol.r * 6.0 && !city;
    // Planks on the quay, slabs on the runway, boards on the walls
    vec2 slab = city ? uv / ((n.y > 0.7) ? 8.0 : 5.0) : (n.y > 0.7) ? ((abs(p.x) < 17.5) ? uv / 8.0 : vec2(uv.x / 0.26, uv.y / 3.6 + 0.37 * floor(uv.x / 0.26))) : uv / vec2(6.0, 0.6);
    bool boards = !city && n.y > 0.7 && abs(p.x) >= 17.5;
    if (water) {
      slab = vec2(0.5);
      float wave = sin(p.z * 1.1 + T * 0.8 + 2.0 * sin(p.x * 0.9 + T * 0.3)) + sin(p.z * 0.43 - T * 0.5 + p.x * 1.7);
      float near = 1.0 - smoothstep(0.5, 2.5, fwidth(p.z));
      albedo *= 0.85 + near * (0.18 * wave + 1.6 * smoothstep(1.55, 1.95, wave));
    }
    float seam = boards ? max(gridLine(slab.x, 0.024), gridLine(slab.y, 0.0018)) : max(gridLine(slab.x, 0.012), gridLine(slab.y, 0.012));
    if (boards && !water) {
      // Grain along each board, dark at its ends, two nails there; worn grey in patches
      float px = max(fwidth(uv.x), 0.3 * fwidth(uv.y)), id = h21(floor(slab) + 3.0), v = 1.0 - smoothstep(0.004, 0.03, px), end = min(fract(slab.y), 1.0 - fract(slab.y)) * 3.6;
      float grain = soft2(vec2(uv.x / 0.011 + 3.0 * soft2(uv * vec2(7.0, 0.9)), uv.y / 0.55 + id * 40.0));
      albedo *= mix(1.0, 0.70 + 0.56 * grain, v) * (1.0 - 0.18 * v * smoothstep(0.10, 0.0, end));
      vec2 nail = vec2(abs(abs(fract(slab.x) - 0.5) - 0.27) * 0.26, abs(end - 0.05));
      albedo *= 1.0 - 0.6 * v * smoothstep(0.009, 0.005, length(nail));
      float worn = smoothstep(0.45, 0.80, soft2(uv / 3.1) * 0.65 + soft2(uv / 0.7) * 0.35);
      albedo = mix(albedo, vec3(dot(albedo, vec3(0.4, 0.45, 0.15))) * vec3(1.12, 1.05, 0.96) * 1.15, 0.55 * worn);
    }
    albedo *= (0.82 + 0.30 * mix(0.5, h21(floor(slab)), 1.0 - smoothstep(0.4, 1.6, fwidth(slab.x) + fwidth(slab.y)))) * (1.0 - 0.55 * seam);
    float ceil = clamp(0.35 + 0.65 * n.y, 0.12, 1.0) * mix(1.0, 0.75, abs(p.x) / BAY_W);
    lit = vec3(0.80, 0.72, 0.60) * ceil + uNeon.rgb * 0.16 * (1.0 - 0.6 * n.y);
    lit = mix(lit, uNeon.rgb * 0.05 + vec3(0.02) + vec3(0.36, 0.32, 0.27) * smoothstep(uStruct.y + 260.0, uStruct.y + 80.0, abs(p.z)) * max(n.y * 0.6 + 0.4, 0.2), open * (city ? 0.0 : 1.0));
    if (city) lit = vec3(0.45, 0.55, 0.45);
    float outSun = city ? 0.6 : smoothstep(uStruct.y - 30.0, uStruct.y + 2.0, abs(p.z));
    vec3 c = albedo * (lit * (inside || city ? 1.0 : 0.6) + sun * outSun * 1.44 + shine);
    if (n.y > 0.7 && !city) {
      vec3 vl = normalize(V * uAxes);
      vec3 rip = water ? vec3(sin(p.z * 1.3 + T * 0.9) + sin(p.x * 2.1 - T * 0.7 + p.z * 0.6), 0.0, sin(p.z * 0.9 - T * 1.1 + p.x * 1.4)) * 0.03 : vec3(0.0);
      vec3 rl = reflect(-vl, normalize(vec3(0.0, 1.0, 0.0) + rip));
      float fr = 0.04 + (water ? 0.96 : 0.45) * pow(1.0 - clamp(vl.y, 0.0, 1.0), 4.0);
      float blur = water ? 0.0 : h21(floor(slab) + 7.0);
      c += bayReflection(p, rl, blur) * fr * (0.55 + 0.45 * (1.0 - blur)) * step(abs(p.z), uStruct.y + 60.0);
    }
    fragColor = vec4(c, 1.0);
    return;
  }

  if (m == 7) {
    // City floor: rings and avenues in the same layout as `moon_city`
    float r = length(p.xz);
    float a = atan(p.x, p.z);
    a = a < 0.0 ? a + 6.2831853 : a;
    float k = floor((r - 240.0) / 118.0);
    float inBand = r - 240.0 - k * 118.0;
    float rmid = 240.0 + k * 118.0 + 70.0;
    float blocks = 12.0 * exp2(max(floor(log2(6.2831853 * rmid / 12.0 / 100.0)), 0.0));
    float arc = 6.2831853 / blocks;
    float ai = floor(a / arc + 0.5);
    float side = abs(a - ai * arc) * r;
    float per = blocks / 12.0;
    float hw = (mod(ai, per) < 0.5) ? 13.0 : 6.0;
    bool grid = r > 240.0 && r < uStruct.y - 130.0;
    float px = max(fwidth(r), 0.02);
    float ringRoad = grid ? 1.0 - smoothstep(22.0 - px, 22.0 + px, inBand) : 0.0;
    float radial = grid ? 1.0 - smoothstep(hw - px, hw + px, side) : 0.0;
    float road = max(ringRoad, radial);
    float runway = (p.z > 240.0 && p.z < uStruct.y - 120.0) ? 1.0 - smoothstep(38.0 - px, 38.0 + px, abs(p.x)) : 0.0;
    vec2 slab = p.xz / 9.0;
    albedo *= 0.80 + 0.45 * h21(floor(slab)) * (1.0 - smoothstep(0.3, 1.5, px / 9.0));
    albedo = mix(albedo, vec3(0.045, 0.048, 0.056), max(road, runway));
    // Kerb lights and a moving stream of traffic on ring roads and avenues
    float fine = 1.0 - smoothstep(1.5, 9.0, px);
    float kerb = grid ? max(exp(-pow((inBand - 22.0) / 0.5, 2.0)) * (1.0 - radial), exp(-pow((side - hw) / 0.5, 2.0)) * (1.0 - ringRoad)) : 0.0;
    vec3 warm = vec3(1.0, 0.62, 0.28);
    vec3 pool = vec3(0.0);
    if (k >= 0.0 && k < 6.0 && grid) {
      float lampN = floor(6.2831853 * (240.0 + k * 118.0 + 23.4) / 38.0);
      float al = (fract(a / 6.2831853 * lampN) - 0.5) * 6.2831853 * r / lampN;
      float dn = inBand - 20.5;
      pool = vec3(1.0, 0.86, 0.64) * 2.2 * exp(-(al * al + dn * dn) / 90.0) * mix(0.35, 1.0, night) * ((p.z > 0.0 && abs(p.x) < 46.0) ? 0.0 : 1.0);
    }
    glow += mix(uNeon.rgb, warm, 0.35) * kerb * 0.45 * fine;
    float near = 1.0 - smoothstep(0.12, 1.0, px);
    float haze = 1.0 - near;
    if (near > 0.0 && r > 240.0) {
      // Up close: grit, patches, painted lines, crossings, covers; slabs beside the road
      float fineG = 1.0 - smoothstep(0.01, 0.07, px);
      float grit = mix(0.5, soft2(p.xz / 0.035), fineG);
      float broad = soft2(p.xz / 7.0) * 0.6 + soft2(p.xz / 1.4) * 0.4;
      vec3 tar = vec3(0.070, 0.071, 0.076) * (0.65 + 0.45 * broad) * (0.70 + 0.60 * grit);
      float mend = step(0.88, h21(floor(p.xz / vec2(5.3, 3.1)) + 31.0));
      tar *= 1.0 - 0.28 * mend;
      float w = max(0.07, px * 0.7);
      float paint = 0.0;
      if (radial < 0.5) {
        paint = max(smoothstep(w + px, w, abs(inBand - 11.0)) * step(0.45, fract(a * r / 9.0)), smoothstep(w + px, w, min(abs(inBand - 0.9), abs(inBand - 21.1))));
        paint *= step(0.5, ringRoad);
      } else {
        float cross = step(22.6, inBand) * step(inBand, 26.0);
        paint = max(smoothstep(w + px, w, side) * step(0.45, fract(r / 9.0)) * step(26.5, inBand), cross * step(0.5, fract(side / 1.1)));
        paint = max(paint, smoothstep(w + px, w, abs(side - hw + 0.9)) * step(26.5, inBand));
      }
      tar = mix(tar, vec3(0.50, 0.49, 0.46), clamp(paint, 0.0, 1.0) * (0.35 + 0.5 * broad));
      vec2 mc = p.xz / 19.0, mi = floor(mc);
      vec2 mo = (fract(mc) - 0.2 - 0.6 * vec2(h21(mi), h21(mi + 9.0))) * 19.0;
      float lid = length(mo);
      tar = mix(tar, vec3(0.10, 0.10, 0.11) * (0.7 + 0.6 * step(0.5, fract((mo.x + mo.y) * 6.0))), smoothstep(0.46 + px, 0.44, lid));
      tar *= 1.0 - 0.6 * smoothstep(0.05 + px, 0.03, abs(lid - 0.47));
      vec2 q = p.xz / 1.2;
      vec3 walk = vec3(0.21, 0.21, 0.215) * (0.75 + 0.35 * h21(floor(q))) * (1.0 - 0.45 * max(gridLine(q.x, 0.012), gridLine(q.y, 0.012))) * (0.80 + 0.35 * broad) * (0.85 + 0.30 * grit);
      float rim = max(smoothstep(0.35, 0.25, abs(inBand - 22.3)) * (1.0 - radial), smoothstep(0.35, 0.25, abs(side - hw - 0.3)) * (1.0 - ringRoad));
      walk = mix(walk, vec3(0.34, 0.33, 0.32), rim * (grid ? 1.0 : 0.0));
      float dust = smoothstep(0.55, 0.85, soft2(p.xz / 4.1 + 17.0) * 0.6 + broad * 0.4);
      vec3 close = mix(mix(walk, tar, road), vec3(0.24, 0.235, 0.23), dust * 0.40);
      albedo = mix(albedo, close, near * (1.0 - runway));
    }
    float lane = (inBand < 11.0) ? 1.0 : -1.0;
    float cars = step(0.86, h21(vec2(floor((a * r * lane + T * 22.0) / 14.0), k * 2.0 + lane))) * step(0.3, fract((a * r * lane + T * 22.0) / 14.0));
    glow += ((lane > 0.0) ? vec3(1.0, 0.90, 0.75) : vec3(1.0, 0.10, 0.06)) * cars * exp(-pow((abs(inBand - 11.0) - 5.0) / 1.2, 2.0)) * ringRoad * 1.6 * fine * haze;
    // From afar individual lamps merge into glowing streets
    glow += mix(warm, uNeon.rgb, radial * 0.7) * road * (0.12 * haze + 0.45 * (1.0 - fine)) * (1.0 - runway);
    if (runway > 0.0) {
      float dash = step(abs(p.x), 0.6) * step(0.5, fract(p.z / 50.0));
      float th = step(abs(abs(p.x) - 17.0), 13.0) * step(0.5, fract(p.x / 7.0)) * step(abs(p.z - uStruct.y + 160.0), 18.0);
      albedo = mix(albedo, vec3(0.65), max(dash, th) * runway);
      float studs = exp(-pow((abs(p.x) - 36.0) / 0.7, 2.0)) * smoothstep(0.30, 0.42, abs(fract(p.z / 24.0) - 0.5) );
      glow = mix(glow, uNeon.rgb * studs * 2.2, runway);
    }
    // Plaza around the hub
    float rings = (r < 240.0) ? gridLine(r / 24.0, 0.03) : 0.0;
    if (r < 240.0) {
      float at = (fract(a / 6.2831853 * 24.0) - 0.5) * 6.2831853 * r / 24.0, dn = abs(r - 190.0) - 1.6;
      pool += vec3(1.0, 0.86, 0.64) * 2.2 * exp(-(at * at + dn * dn) / 90.0) * mix(0.35, 1.0, night) * ((p.z > 0.0 && abs(p.x) < 62.0) ? 0.0 : 1.0);
      float close = near * smoothstep(60.0, 70.0, r);
      if (close > 0.0) {
        // Laid in courses around the middle; darker ones carry the strips of light
        float d = abs(fract(r / 24.0 + 0.5) - 0.5) * 24.0, wide = d < 1.5 ? 0.75 : 1.5;
        float course = floor(r / wide), many = floor(6.2831853 * (course + 0.5) * wide / (d < 1.5 ? 0.9 : 2.5));
        float u = a / 6.2831853 * many + 0.5 * mod(course, 2.0);
        vec2 e = vec2(0.5 - abs(fract(r / wide) - 0.5), 0.5 - abs(fract(u) - 0.5)) * vec2(wide, 6.2831853 * r / many);
        float joint = smoothstep(0.018 + px * 0.6, 0.008, min(e.x, e.y)) * (1.0 - smoothstep(0.05, 0.4, px));
        float id = h21(vec2(floor(u), course) + 3.0), grit = mix(0.5, soft2(p.xz / 0.030), 1.0 - smoothstep(0.01, 0.06, px));
        float broad = soft2(p.xz / 9.0) * 0.6 + soft2(p.xz / 1.7) * 0.4;
        vec3 laidC = (d < 1.5 ? vec3(0.085, 0.088, 0.098) : mix(vec3(0.185, 0.185, 0.190), vec3(0.245, 0.238, 0.225), id)) * (0.88 + 0.24 * h21(vec2(course, floor(u)))) * (0.78 + 0.44 * grit) * (0.80 + 0.36 * broad);
        laidC *= 1.0 - 0.62 * joint;
        // Dust that boots and wheels carry about, left where nobody walks
        float dust = smoothstep(0.50, 0.82, soft2(p.xz / 5.3 + 11.0) * 0.55 + broad * 0.45 + joint * 0.10);
        laidC = mix(laidC, vec3(0.27, 0.265, 0.255) * (0.8 + 0.4 * grit), dust * 0.55);
        float groove = smoothstep(0.26 + px, 0.26, d);
        laidC = mix(laidC, vec3(0.34, 0.35, 0.37), groove);
        albedo = mix(albedo, laidC, close);
        rings = mix(rings, smoothstep(0.11 + px, 0.11, d) * 1.3, close);
      }
    }
    glow += uNeon.rgb * rings * 0.8;
    // Everything here also stands in the light of thousands of windows
    vec3 c = albedo * (sun * 1.44 + shine + vec3(0.17, 0.165, 0.20) * mix(0.42, 1.0, night) * (1.0 - 0.6 * r / uStruct.y) + pool);
    fragColor = vec4(c + glow * mix(0.18, 1.0, night), 1.0);
    return;
  }

  if (m == 3) {
    // Slabs of fused regolith, swept by the lamps of the town
    vec2 s1 = p.xz / 7.0, s2 = p.xz / 56.0;
    float fine = 1.0 - smoothstep(0.25, 1.1, fwidth(s1.x) + fwidth(s1.y));
    float joints = max(gridLine(s1.x, 0.010), gridLine(s1.y, 0.010)) * 0.45 * fine + max(gridLine(s2.x, 0.004), gridLine(s2.y, 0.004)) * 0.5;
    albedo *= (0.82 + 0.26 * mix(0.5, h21(floor(s1)), fine) + 0.16 * (h21(floor(s2)) - 0.5)) * (1.0 - joints);
    float px0 = max(length(fwidth(p.xz)), 0.001);
    float near = 1.0 - smoothstep(0.15, 1.2, px0);
    // Dust drifts over the slabs, thicker in patches and along the joints; oil and scorched spots
    float drift = soft2(p.xz / 31.0) * 0.6 + soft2(p.xz / 6.3) * 0.4;
    float cover = smoothstep(0.46, 0.78, drift + joints * 0.25 * near);
    float grain = mix(0.5, soft2(p.xz / 0.11) * 0.5 + soft2(p.xz / 0.031) * 0.5, 1.0 - smoothstep(0.008, 0.08, px0));
    albedo = mix(albedo, vec3(0.30, 0.295, 0.285) * (0.75 + 0.5 * grain), cover * 0.62);
    // Oil: small, ragged, and only on some of the slabs
    float ragged = soft2(p.xz / 1.9 + 40.0) + 0.45 * soft2(p.xz / 0.45) + 0.22 * soft2(p.xz / 0.12);
    float spot = smoothstep(1.16, 1.34, ragged) * step(0.62, h21(floor(s1) + 5.0));
    albedo *= 1.0 - 0.34 * spot * near;
    albedo *= 0.94 + 0.12 * grain;
    float r = length(p.xz) / max(uStruct.y, 1.0);
    vec3 lamps = mix(vec3(0.20, 0.17, 0.13), uNeon.rgb * 0.16, 0.35) * night * exp(-2.2 * r * r) * (city ? 1.0 : 0.4);
    if (city && r > 0.02) {
      // Lamps along every fourth ring road and twelve avenues; from afar their pools of light run together
      float rad = length(p.xz), ang = atan(p.x, p.z) / 6.2831853;
      float px = max(fwidth(rad), length(fwidth(p.xz)));
      float ring = rad / 296.0 + 0.5;
      float k = floor(ring);
      float n = max(floor(6.2831853 * k * 296.0 / 46.0), 1.0);
      float off = abs(fract(ring) - 0.5) * 296.0;
      float along = (fract(ang * n) - 0.5) * 6.2831853 * k * 296.0 / n;
      float side = abs(fract(ang * 12.0) - 0.5) / 12.0 * 6.2831853 * rad;
      float step1 = (fract(rad / 46.0) - 0.5) * 46.0;
      float blend = smoothstep(8.0, 30.0, px);
      float onRing = step(0.5, k) * exp(-off * off / 260.0) * mix(exp(-along * along / 260.0), 0.6, blend);
      float onWay = exp(-side * side / 260.0) * mix(exp(-step1 * step1 / 260.0), 0.6, blend);
      lamps += vec3(1.0, 0.72, 0.44) * (max(onRing, onWay) * 0.9 + 0.035) * night * smoothstep(0.98, 0.90, r);
      float lane = max(smoothstep(7.0 + px, 7.0, off), smoothstep(7.0 + px, 7.0, side));
      albedo *= 1.0 - 0.45 * lane;
      // Wheels have worn two pairs of tracks into the dust of each road
      float best = min(off, side);
      float along2 = (off < side) ? ang * 6.2831853 * rad : rad;
      float wheel = min(abs(abs(best - 3.4) - 0.95), 4.0);
      float worn = smoothstep(0.42 + px0, 0.30, wheel) * (0.55 + 0.45 * soft2(vec2(along2 / 9.0, best)));
      float tread = 1.0 - 0.35 * step(0.5, fract(along2 / 0.34 + abs(fract(best * 1.6) - 0.5))) * (1.0 - smoothstep(0.04, 0.16, px0));
      albedo *= 1.0 - 0.34 * worn * tread * near;
      // Line in the middle and along the edge
      float edge = exp(-pow((best - 6.4) / max(0.10, px0), 2.0));
      albedo = mix(albedo, vec3(0.62, 0.60, 0.54), edge * 0.55 * near * (0.6 + 0.4 * soft2(p.xz / 1.3)));
    }
    fragColor = vec4(albedo * (sun * 1.44 + shine + lamps + vec3(0.02, 0.022, 0.03)), 1.0);
    return;
  }
  if (m == 11) {
    // Paint, wood and cloth; under the roof the lanterns light it
    // Only stations have that hall; the cities of the Moon stand under the sky
    float inside = (city ? 0.0 : 1.0 - uAir.w) * step(abs(p.z), uStruct.y + 4.0) * step(abs(p.x), BAY_W + 4.0) * step(-1.0, p.y) * step(p.y, 86.0);
    vec3 fill = vec3(0.034, 0.038, 0.050) + uNeon.rgb * (city ? 0.010 : 0.03) + inside * (vec3(0.50, 0.44, 0.36) + uNeon.rgb * 0.12) * (0.75 + 0.25 * n.y);
    if (vMat > 11.1) {
      vec3 t = normalize(cross(abs(n.y) < 0.8 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), n));
      vec3 k = cross(n, t);
      vec3 q = vec3(dot(p, t), dot(p, k), 0.0);
      if (vMat < 11.35) {
        // Ridges of sheet metal, 0.28 m apart
        float w = q.x / 0.28, v = 1.0 - smoothstep(0.15, 0.6, fwidth(w));
        float s = sin(w * 6.2831853);
        N = normalize(N + uAxes * t * clamp(s * 1.8, -0.75, 0.75) * v);
        albedo *= 1.0 - 0.22 * v * smoothstep(0.2, -0.9, cos(w * 6.2831853));
        float rust = smoothstep(0.55, 0.85, soft2(vec2(q.x / 0.35, p.y / 2.6)) * 0.6 + soft2(q.xy / 1.7) * 0.4);
        albedo = mix(albedo, vec3(0.20, 0.15, 0.12), rust * 0.35);
      } else if (vMat > 11.55) {
        // Polished: the globe below, the sky, the sun
        vec3 R = reflect(-V, N);
        float down = -(R * uAxes).y;
        glow = albedo * (vec3(0.05, 0.055, 0.07) + shine * 1.6 * smoothstep(-0.1, 0.5, down) + 6.0 * pow(max(dot(R, sunDir), 0.0), 900.0) * seen + 0.35 * pow(max(dot(R, sunDir), 0.0), 8.0) * seen);
        albedo *= 0.30;
      } else {
        // Crinkled foil
        float v = 1.0 - smoothstep(0.03, 0.20, length(fwidth(q.xy)));
        vec2 a = q.xy / vec2(0.21, 0.13) + 0.35 * sin(q.yx / 0.19), c = q.xy / vec2(0.045, 0.075) + 9.0;
        vec2 g = vec2(soft2(a) + 0.6 * soft2(c), soft2(a + 31.0) + 0.6 * soft2(c + 17.0)) - 0.8;
        N = normalize(N + uAxes * (t * g.x + k * g.y) * 0.55 * v);
        vec3 R = reflect(-V, N);
        glow = albedo * (0.06 + shine * 0.8 * smoothstep(0.2, -0.8, (R * uAxes).y) + 0.55 * pow(max(dot(R, sunDir), 0.0), 5.0) * seen);
        albedo *= 0.75;
      }
      ndl = max(dot(N, sunDir), 0.0);
      sun = ndl * seen;
    }
    vec3 H = normalize(sunDir + V);
    fragColor = vec4(glow + albedo * (sun * mix(1.44, 0.8, inside) + shine + fill) + vec3(0.06) * pow(max(dot(N, H), 0.0), 40.0) * sun, 1.0);
    return;
  }
  if (foliage) {
    float through = max(-dot(N, sunDir), 0.0) * 0.35 * uStruct.z;
    vec3 fill = vec3(0.075, 0.082, 0.090) * (0.6 + 0.4 * n.y) + uNeon.rgb * 0.015;
    fragColor = vec4(albedo * leafTone * (sun * 1.44 + shine + fill) + albedo * vec3(1.3, 1.1, 0.4) * through, 1.0);
    return;
  }
  if (m == 10) {
    // Rock, soil and what grows on it
    float px = max(max(length(fwidth(p)), 0.0005), 0.001);
    float v1 = 1.0 - smoothstep(0.10, 0.9, px), v2 = 1.0 - smoothstep(0.012, 0.09, px);
    if (vCol.g > vCol.r * 1.25 && vCol.g > vCol.b * 1.25) {
      vec3 far = vCol * (0.75 + 0.5 * soft2(uv / 23.0)) * (0.85 + 0.3 * soft2(uv / 6.0));
      albedo = mix(far, lawn(uv, v1, v2) * (0.6 + 2.2 * vCol.g), lined ? 0.30 : 0.75);
    } else {
      bool sand = vCol.r > vCol.b * 1.55, loose = vMat > 10.2;
      vec3 slope = vec3(0.0);
      float tone = 0.0, amp = 0.5;
      vec3 q = p / 27.0;
      for (int i = 0; i < 6; i++) {
        float size = 27.0 / exp2(float(i) * 1.72);
        float v = 1.0 - smoothstep(0.12, 0.6, px / size);
        if (v <= 0.0) break;
        vec4 s = soft3(q + float(i) * 11.0);
        slope += s.xyz * v * (sand ? 0.12 : (loose ? 0.05 + 0.06 * float(i) : 0.30));
        tone += (s.w - 0.5) * amp * v * (loose ? 0.45 : 1.0);
        // Cracks
        if (!city && !sand && !loose && i > 0 && i < 4) tone -= 0.20 * v * (1.0 - smoothstep(0.0, 0.05, abs(s.w - 0.5)));
        amp *= 0.82;
        q *= 3.294;
      }
      if (!sand && !city && !loose) {
        vec4 b1 = bowl(p / 74.0), b2 = bowl(p / 21.0 + 5.0), b3 = bowl(p / 6.3 + 11.0);
        float w3 = 1.0 - smoothstep(0.3, 1.2, px);
        slope -= (b1.xyz + b2.xyz + b3.xyz * w3) * 0.85;
        tone -= (b1.w + b2.w + b3.w * w3) * 0.16;
      }
      N = normalize(N - uAxes * (slope - n * dot(slope, n)));
      ndl = max(dot(N, sunDir), 0.0);
      sun = ndl * seen;
      albedo *= 0.92 + 1.05 * tone;
      albedo = mix(albedo, albedo * vec3(1.12, 0.98, 0.84), smoothstep(0.45, 0.7, soft2(uv / 13.0)) * (loose ? 0.0 : city ? 1.0 : 0.4));
    }
    vec3 fill = city ? vec3(0.03, 0.033, 0.045) * (0.5 + night) : (vec3(0.030, 0.034, 0.045) + uNeon.rgb * 0.02);
    fragColor = vec4(albedo * (sun * 1.44 + shine + fill), 1.0);
    return;
  }

  if (m == 4) {
    // Lunar high-rise: pressurised facade with long window bands
    vec3 t = normalize(cross(vec3(0.0, 1.0, 0.0), n + vec3(1e-4)));
    vec2 w = vec2(dot(p, t) / 3.6, p.y / 4.0);
    vec2 fw = fwidth(w);
    float vis = 1.0 - smoothstep(0.35, 1.1, max(fw.x, fw.y));
    if (abs(n.y) < 0.5) {
      vec2 cell = floor(w), f = fract(w);
      float bseed = h21(floor(vCol.rg * 91.0) + floor(n.xz * 3.0 + 9.0));
      vec2 e = max(fw, vec2(0.02));
      float pane = smoothstep(0.10 - e.x, 0.10 + e.x, f.x) * smoothstep(0.90 + e.x, 0.90 - e.x, f.x)
                 * smoothstep(0.26 - e.y, 0.26 + e.y, f.y) * smoothstep(0.84 + e.y, 0.84 - e.y, f.y);
      float floorLit = step(0.80, h21(vec2(cell.y, bseed * 57.0)));
      float on = max(step(0.60, h21(cell + bseed * 113.0)), floorLit);
      float ht = h21(cell * 1.7 + 3.0);
      vec3 tint = (bseed < 0.45) ? mix(vec3(1.0, 0.72, 0.40), vec3(1.0, 0.86, 0.62), ht) : mix(vec3(0.50, 0.80, 1.0), vec3(0.85, 0.94, 1.0), ht);
      if (bseed > 0.90) tint = uNeon.rgb;
      albedo = mix(albedo, vec3(0.03, 0.045, 0.07), pane * vis);
      albedo *= mix(0.75, 1.0, vis);
      // Farther out, clusters of lit rooms stand in for single windows
      vec2 w2 = w / vec2(4.0, 3.0);
      float v2 = 1.0 - smoothstep(0.4, 1.2, max(fw.x / 4.0, fw.y / 3.0));
      float close = 1.0 - smoothstep(0.035, 0.11, max(fw.x, fw.y));
      vec3 pic = vec3(0.0);
      if (close > 0.0) {
        // Up close the panes lie deep in the wall, with a frame, and behind them there are rooms
        vec3 vl = normalize(V * uAxes);
        float vn = max(dot(vl, n), 0.06);
        vec2 slide = vec2(dot(vl, t), vl.y) / vn;
        vec2 q = f - slide * 0.30 / vec2(3.6, 4.0);
        vec2 lo = vec2(0.10, 0.26), hi = vec2(0.90, 0.84);
        vec2 inq = step(lo, q) * step(q, hi);
        float deep = inq.x * inq.y;
        vec2 c0 = min(q - lo, hi - q);
        float rim = min(min(c0.x * 3.6, c0.y * 4.0), min(abs(q.x - 0.5) * 3.6, abs(q.y - 0.66) * 4.0 + step(0.5, h21(vec2(bseed, 3.0)))));
        float bar = (1.0 - smoothstep(0.045, 0.06, rim)) * deep;
        // The room: 3.6 m wide, 3.3 m high and 4.5 m deep
        vec3 o = vec3(q.x * 3.6, q.y * 4.0 - 0.35, 0.0);
        vec3 d = vec3(-slide, 1.0);
        float tx = ((d.x > 0.0 ? 3.55 : 0.05) - o.x) / (abs(d.x) < 1e-3 ? 1e-3 : d.x);
        float ty = ((d.y > 0.0 ? 3.30 : 0.0) - o.y) / (abs(d.y) < 1e-3 ? 1e-3 : d.y);
        float tz = 4.5;
        float th = min(min(abs(tx), abs(ty)), tz);
        vec3 hit = o + d * th;
        float who = h21(cell * 2.3 + bseed * 41.0);
        vec3 wall = mix(vec3(0.62, 0.58, 0.52), vec3(0.42, 0.48, 0.54), step(0.5, who));
        vec3 rc = wall * (0.55 + 0.45 * hit.y / 3.3);
        if (th == abs(ty)) {
          rc = (d.y > 0.0) ? vec3(0.75) + 1.8 * step(abs(hit.x - 1.8), 0.7) * step(abs(hit.z - 2.0), 0.18) : vec3(0.26, 0.20, 0.15);
        } else if (th == tz) {
          // Shelves, a door or a picture on the far wall
          vec2 s = hit.xy;
          if (who < 0.4) rc *= mix(1.0, 0.25 + 0.75 * h21(floor(s / vec2(0.14, 0.42)) + who), step(s.x, 2.4) * step(s.y, 2.1));
          else if (who < 0.7) rc = mix(rc, vec3(0.16, 0.13, 0.11), step(abs(s.x - 2.6), 0.45) * step(s.y, 2.1));
          else rc = mix(rc, 0.3 + 0.4 * cos(who * 40.0 + vec3(0.0, 2.0, 4.0)), step(abs(s.x - 1.6), 0.6) * step(abs(s.y - 1.7), 0.35));
        }
        // A table with a lamp halfway in
        vec3 mid = o + d * 1.7;
        if (th > 1.7 && who > 0.3) {
          float desk = step(abs(mid.x - 1.8 - (who - 0.6)), 0.75) * step(mid.y, 0.76) * max(step(0.70, mid.y), step(abs(abs(mid.x - 1.8 - (who - 0.6)) - 0.70), 0.04));
          rc = mix(rc, vec3(0.20, 0.14, 0.09), desk);
          rc += vec3(1.4, 1.0, 0.6) * step(length(mid.xy - vec2(1.5 + who * 0.4, 1.02)), 0.11);
        }
        // Blinds, drawn down some way
        float blind = step(0.55, h21(cell * 3.1 + 8.0)) * step(0.84 - 0.58 * h21(cell + 21.0), q.y);
        rc = mix(rc, vec3(0.62, 0.60, 0.55) * (0.72 + 0.28 * step(0.3, fract(q.y * 40.0))), blind);
        float power = on * mix(0.30, 1.25, night) * (0.6 + 0.6 * ht);
        pic = (rc * tint * (power + 0.02) + rc * 0.10 * sun) * deep * (1.0 - bar);
        vec3 cheek = vCol * 0.42;
        vec3 inwall = mix(cheek, vec3(0.30, 0.31, 0.33), bar);
        float hole = pane * vis;
        albedo = mix(albedo, mix(inwall, vec3(0.02), deep * (1.0 - bar)), hole * close);
        // The upper edge and the sunny side throw a shadow on what lies deeper
        vec3 sl = normalize(sunDir * uAxes);
        vec2 thrown = f + vec2(dot(sl, t), sl.y) / max(dot(sl, n), 0.08) * 0.30 / vec2(3.6, 4.0);
        float open = step(lo.x, thrown.x) * step(thrown.x, hi.x) * step(lo.y, thrown.y) * step(thrown.y, hi.y);
        sun *= mix(1.0, open, hole * close);
        // Sill, joints of the wall, piers between the bays, streaks under the sills
        float wallOnly = (1.0 - pane) * close;
        vec2 j2 = vec2(w.x * 0.5, w.y);
        float slope = bevel(j2.y, 0.016) + bevel(w.y - 0.23, 0.02);
        float slopeX = bevel(j2.x, 0.012) + bevel(w.x - 0.08, 0.02) + bevel(w.x + 0.08, 0.02);
        N = normalize(N + (uAxes * vec3(0.0, 1.0, 0.0) * slope + uAxes * t * slopeX) * 0.55 * wallOnly);
        ndl = max(dot(N, sunDir), 0.0);
        sun = mix(sun, ndl * seen, wallOnly);
        albedo *= 1.0 - 0.45 * wallOnly * max(gridLine(j2.x, 0.004), gridLine(j2.y, 0.005));
        float streak = soft2(vec2(w.x * 14.0, w.y * 0.6)) * smoothstep(0.0, 0.26, f.y) * step(f.y, 0.27);
        albedo *= 1.0 - 0.28 * streak * wallOnly;
        albedo *= 0.90 + 0.20 * mix(0.5, soft2(vec2(w.x, w.y) * 5.0), close);
      }
      float room = mix(0.42, step(0.52, h21(floor(w2) + bseed * 31.0)) * (0.5 + 0.7 * h21(floor(w2) + 5.0)), v2);
      glow = tint * mix(0.62 * room, pane * on * (0.55 + 0.6 * ht), vis) * mix(0.08, 1.7, night);
      glow = mix(glow, pic * pane, close * vis);
      gloss = 0.5 * pane * vis;
    } else {
      albedo *= 0.55 + 0.35 * h21(floor(uv / 6.0));
      float v = 1.0 - smoothstep(0.05, 0.5, length(fwidth(uv)));
      albedo *= 1.0 - 0.35 * v * max(gridLine(uv.x / 2.0, 0.012), gridLine(uv.y / 3.0, 0.008));
      albedo = mix(albedo, vec3(0.27, 0.265, 0.26), 0.5 * smoothstep(0.45, 0.8, soft2(uv / 3.1)));
    }
  } else if (m == 6) {
    // Solar cells
    float g = max(gridLine(uv.x / 4.0, 0.03), gridLine(uv.y / 4.0, 0.03));
    float big = max(gridLine(uv.x / 44.0 + 0.5, 0.012), gridLine(uv.y / 22.0, 0.02));
    if (vMat > 6.1) {
      // Cells of a hand's breadth with their fine wires
      vec2 q = uv / 0.6;
      g = max(gridLine(q.x, 0.02), gridLine(q.y, 0.02));
      big = 0.35 * max(gridLine(q.x * 3.0, 0.03), 0.0);
    }
    albedo = mix(vCol * (0.8 + 0.5 * h21(floor(uv / (vMat > 6.1 ? 0.6 : 4.0)))), vec3(0.45, 0.47, 0.50), max(g * 0.5, big));
    gloss = 0.9;
  } else if (m == 5 || m == 9) {
    // Dome glass, screen-door blended (TAA resolves it)
    float fr = pow(1.0 - abs(dot(N, V)), 3.0);
    float frame = (m == 9) ? 0.0 : max(gridLine(atan(p.x, p.z) * 200.0, 0.06), gridLine(p.y / 7.0, 0.05));
    float d = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588 * mod(floor(T * 60.0), 64.0), vec2(0.06711056, 0.00583715))));
    if (d > 0.14 + 0.6 * fr + 0.6 * frame) discard;
    vec3 c = vCol * (0.10 + sun * 0.7) + vec3(1.4) * pow(max(dot(reflect(-sunDir, N), V), 0.0), 220.0) * uStruct.z + uNeon.rgb * (0.06 + 0.25 * fr) * (0.3 + night);
    fragColor = vec4(c, 1.0);
    return;
  } else {
    // Hull plating: two panel scales, a few inhabited decks showing lit portholes
    float far = 1.0 - smoothstep(0.15, 0.7, fwidth(uv.x) * 0.2 + fwidth(uv.y) * 0.2);
    vec2 a1 = uv / vec2(22.0, 11.0);
    a1.x += 0.5 * mod(floor(a1.y), 2.0);
    vec2 a2 = uv / vec2(5.5, 3.7);
    float tone = 0.80 + 0.28 * h21(floor(a1)) + (h21(floor(a2)) - 0.5) * 0.18 * far;
    float seam = max(gridLine(a1.x, 0.008), gridLine(a1.y, 0.014)) * 0.6 + max(gridLine(a2.x, 0.012), gridLine(a2.y, 0.016)) * 0.3 * far;
    albedo *= tone * (1.0 - seam);
    float near = 1.0 - smoothstep(0.02, 0.12, max(fwidth(uv.x), fwidth(uv.y)));
    if (near > 0.0) {
      // Up close: plates with bevelled edges and rivets, hatches, gills, dust and scratches
      vec3 e1 = (abs(n.y) > 0.7 || abs(n.x) <= abs(n.z)) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
      vec3 e2 = (abs(n.y) > 0.7) ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
      vec2 cell = floor(a2), f = fract(a2) * vec2(5.5, 3.7);
      float kind = h21(cell + 71.0);
      vec2 tilt = vec2(bevel(a2.x, 0.018), bevel(a2.y, 0.026)) * 0.7;
      vec2 edge = min(f, vec2(5.5, 3.7) - f);
      // Rivets in a row along the edges
      vec2 rv = vec2(abs(fract((edge.y < edge.x ? f.x : f.y) / 0.42) - 0.5) * 0.42, min(edge.x, edge.y) - 0.20);
      float rd = length(rv);
      float fineR = near * (1.0 - smoothstep(0.012, 0.05, max(fwidth(uv.x), fwidth(uv.y))));
      albedo *= 1.0 - 0.35 * fineR * smoothstep(0.045, 0.030, abs(rd - 0.02));
      if (kind < 0.10) {
        // Hatch
        vec2 b = abs(f - vec2(2.75, 1.85)) - vec2(1.0, 0.72);
        float d = length(max(b, vec2(0.0))) + min(max(b.x, b.y), 0.0);
        albedo *= 1.0 - 0.5 * smoothstep(0.05, 0.02, abs(d));
        albedo = mix(albedo, vec3(0.62, 0.44, 0.08), 0.8 * step(abs(d + 0.16), 0.035) * step(0.5, fract((f.x + f.y) * 3.0)));
        albedo *= 1.0 - 0.6 * step(abs(f.x - 3.35), 0.06) * step(abs(f.y - 1.85), 0.26);
      } else if (kind < 0.20) {
        // Gills
        vec2 b = abs(f - vec2(2.75, 1.85)) - vec2(1.7, 0.9);
        float in1 = step(max(b.x, b.y), 0.0);
        float s = fract(f.y / 0.20);
        albedo *= 1.0 - in1 * 0.65 * smoothstep(0.35, 0.95, s);
        tilt.y += in1 * 0.5 * (0.5 - s);
      } else if (kind < 0.27) {
        // Pipes along the plate
        float s = (f.y - 1.2) / 0.34;
        float on2 = step(0.0, s) * step(s, 4.0);
        tilt.y += on2 * (fract(s) - 0.5) * 1.9;
        albedo *= 1.0 - on2 * 0.5 * smoothstep(0.34, 0.5, abs(fract(s) - 0.5));
      }
      N = normalize(N + uAxes * (e1 * tilt.x + e2 * tilt.y) * near);
      ndl = max(dot(N, sunDir), 0.0);
      sun = ndl * seen;
      float wear = soft2(uv * vec2(0.9, 0.35)) * 0.6 + soft2(uv * vec2(7.0, 1.2)) * 0.4;
      albedo *= 1.0 - 0.22 * near * smoothstep(0.45, 0.8, wear);
    }
    if (!city && abs(n.y) < 0.8 && dist < 9000.0) {
      vec2 w = uv / vec2(3.2, 5.5);
      float deck = step(0.80, h21(vec2(floor(w.y), floor(uv.x / 110.0))));
      vec2 f = abs(fract(w) - 0.5);
      vec2 e = max(fwidth(w), vec2(0.02));
      float port = smoothstep(0.30 + e.x, 0.30 - e.x, f.x) * smoothstep(0.19 + e.y, 0.19 - e.y, f.y);
      float on = step(0.35, h21(floor(w) + 11.0));
      float v = 1.0 - smoothstep(0.4, 1.2, max(e.x, e.y));
      albedo = mix(albedo, vec3(0.02), port * deck * v);
      glow = mix(vec3(1.0, 0.70, 0.38), vec3(0.65, 0.88, 1.0), step(0.6, h21(vec2(floor(uv.x / 110.0), 3.0)))) * deck * mix(0.10, port * on * 1.5, v);
    }
    gloss = 0.25;
    plated = true;
  }

/*HULL*/  vec3 spill = city ? vec3(0.135, 0.13, 0.155) * mix(0.38, 1.0, night) * exp(-max(p.y, 0.0) / 60.0) + vec3(0.012, 0.016, 0.030)
                    : (vec3(0.030, 0.036, 0.050) + uNeon.rgb * 0.035) * (0.35 + 0.65 * night); // work lights on the hull
  vec3 c = albedo * (sun * 1.44 + shine + spill) + vec3(1.2, 1.15, 1.05) * spec * sun + glow;
  fragColor = vec4(max(c, vec3(0.0)), 1.0);
}
"#

        .replace("/*HULL*/", &if town_shaders::real() { format!("{}  float spec = specH;\n", town_shaders::HULL_GLSL) } else { "  vec3 H = normalize(sunDir + V);\n  float spec = pow(max(dot(N, H), 0.0), mix(24.0, 180.0, gloss)) * gloss;\n".to_string() })    )
}

pub(crate) const CLOUD_VIEW_GLSL: &str = r#"
float readDistKm(vec2 uv, vec3 rd, out bool isSky) {
  float d = textureLod(uDepthTex, uv, 0.0).r;
  bool revZ = uProjParams.z > 0.5;
  isSky = revZ ? (d <= 1e-12) : (d >= 1.0 - 1e-6);
  if (isSky) return 1e9;
  float n = uProjParams.x;
  float f = uProjParams.y;
  float vz = revZ ? (n * f) / max(n + d * (f - n), 1e-7) : (n * f) / max(f - d * (f - n), 1e-7);
  return (vz / max(dot(rd, uCamFwdFov.xyz), 1e-4)) * 0.001;
}

float hgLobe(float mu, float g) {
  float d = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) / (4.0 * ATMO_PI * d * sqrt(max(d, 1e-5)));
}

// 3-lobe Henyey-Greenstein phase function (silver lining forward spike + broad forward + soft back lobe)
float cloudPhase3(float mu) {
  return 0.50 * hgLobe(mu, 0.80) + 0.40 * hgLobe(mu, -0.25) + 0.10 * hgLobe(mu, 0.97);
}

// Ice clouds at 10.5 km, combed out by the wind. The pattern hangs on the Earth, not on the eye, or it would come along
// with whoever flies. `tHit`: how far away they are, km
vec4 evalCirrusLayer(
  vec3 roKm, vec3 rd, float tSceneKm, vec3 sunDir, vec3 camUp,
  float timeSec, vec3 sunCol, vec3 ambCol, float phase3, out float tHit
) {
  const float R_CIRRUS = ATMO_RE + 10.5;
  tHit = 0.0;
  // Seen from above they are but a dull film over land and clouds: they go as the eye leaves them below
  float camKm = length(roKm) - ATMO_RE;
  float above = 1.0 - smoothstep(10.6, 20.0, camKm);
  if (above <= 0.0) return vec4(0.0);
  vec2 hit = atmoRaySphere(roKm, rd, R_CIRRUS);
  float t = (hit.x > 0.0) ? hit.x : hit.y;
  if (t <= 0.0 || t >= tSceneKm || t > 330.0) return vec4(0.0);
  if (camKm < 10.5 && atmoRaySphere(roKm, rd, ATMO_RE).x > 0.0) return vec4(0.0);
  tHit = t;

  vec3 upP = normalize(roKm + rd * t);
  float cosZ = abs(dot(rd, upP));
  float fade = above * (1.0 - smoothstep(130.0, 320.0, t)) * smoothstep(0.02, 0.14, cosZ);
  if (fade <= 0.0) return vec4(0.0);
  // Carried round the axis by the high wind, some 45 m/s
  float turn = timeSec * 0.000007, ct = cos(turn), st = sin(turn);
  vec3 q = vec3(upP.x * ct - upP.z * st, upP.y, upP.x * st + upP.z * ct) * R_CIRRUS;
  // Broad fields with clear sky between them; within a field the wind bends the threads
  vec4 bend = pNoise3Grad(kOctRot * (q * 0.021) + 3.7, 128.0);
  float field = smoothstep(0.50, 0.78, pNoise3Grad(kOctRot * (q * 0.011) + 8.3, 128.0).x * 0.7 + bend.x * 0.3);
  if (field <= 0.0) return vec4(0.0);
  q += (bend.yzw) * vec3(5.0, 7.0, 5.0);
  // Threads run east and west: across them the pattern is much finer
  float sharp = 1.0 - smoothstep(40.0, 150.0, t);
  float n1 = pNoise3Grad(q * vec3(0.060, 0.21, 0.060), 512.0).x;
  float n2 = pNoise3Grad((q + n1 * 3.0) * vec3(0.17, 0.72, 0.17) + 5.1, 2048.0).x;
  float n3 = mix(0.5, pNoise3Grad((q + n2 * 1.1) * vec3(0.46, 2.3, 0.46) + 1.9, 4096.0).x, sharp);
  float n4 = mix(0.5, pNoise3Grad((q + n3 * 0.5) * vec3(1.3, 6.1, 1.3) + 7.7, 8192.0).x, sharp * sharp);
  float wisps = field * smoothstep(0.42, 0.86, n1 * 0.40 + n2 * 0.30 + n3 * 0.19 + n4 * 0.11);
  if (wisps <= 0.002) return vec4(0.0);

  float tau = wisps * 0.34 * fade / max(cosZ, 0.16);
  float alpha = min(1.0 - exp(-tau), 0.52);
  vec3 S = sunCol * (phase3 * 5.2 + 0.55) + ambCol * 0.85;
  return vec4(S * alpha, alpha);
}
"#;

pub fn clouds_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uDepthTex;\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         in vec2 vUv;\nout vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{CLOUD_VIEW_GLSL}\n{}",
        r#"
// Monte-Carlo-fitted cloud multiple scattering (lightweightvk_ai `codeCloudCompute`):
// lateral diffusion inside thick cumulus + warm/cool hemisphere sky diffusion!
float sunMultipleScat(float tauSun, float tauUp, float tauDown, float mu0) {
  float lowOrders = 0.96 * exp(-0.39 * tauSun) * (1.0 - exp(-0.72 * (tauUp + tauDown)));
  float diffusion = 4.6 * pow(max(mu0, 0.05), 1.32) * (tauDown + 0.5) / (tauUp + tauDown + 1.0)
                  * (1.0 - exp(-0.56 * tauUp));
  float lateral = max(tauSun * max(mu0, 0.05) - tauUp, 0.0);
  return (lowOrders + diffusion / (1.0 + lateral / 7.0)) / (4.0 * ATMO_PI);
}

float skyShareScat(float a, float b) {
  return 0.52 * exp(-0.43 * a)
       + 1.15 * (b + 1.0) / (a + b + 2.0) * (1.0 - exp(-1.49 * a)) * (1.0 - exp(-0.28 * (a + b)));
}

// detail: 0 = lighting tap (cheap), 1 = mobile, 2 = desktop, 3 = desktop close-up
float sampleCloudDensity(vec3 pKm, float timeSec, int detail) {
  float h = length(pKm) - ATMO_RE;
  float hNorm = clamp((h - 1.6) / 2.6, 0.0, 1.0);
  if (hNorm <= 0.0 || hNorm >= 1.0) return 0.0;
  // Flat condensation base; coverage shrinks with height so tops dome over instead of ending in slabs
  float base = cumulusBase(pKm, timeSec) - 0.17 * hNorm * hNorm;
  if (base <= 0.485) return 0.0; // empty air: skip all detail octaves

  float erode = 0.045;
  if (detail > 0) {
    // Billow noise |2n-1|: rounded lobes separated by sharp creases = cauliflower cumulus
    vec3 q = kOctRot * (pKm * 1.35) + vec3(timeSec * 0.030, 0.0, timeSec * 0.018);
    float b2 = abs(pNoise3Grad(q, 512.0).x * 2.0 - 1.0);
    float b3 = b2;
    float b4 = b2;
    if (detail > 1) b3 = abs(pNoise3Grad(kOctRot * (q * 2.3), 1024.0).x * 2.0 - 1.0);
    if (detail > 2) b4 = abs(pNoise3Grad(q * 5.7, 2048.0).x * 2.0 - 1.0);
    erode = (1.0 - (b2 * 0.52 + b3 * 0.31 + b4 * 0.17)) * 0.115 - 0.030;
  }
  return smoothstep(0.485, 0.575, base - erode) * smoothstep(0.0, 0.07, hNorm);
}


// Static Interleaved Gradient Noise (Jimenez) — zero grid periodicity, zero temporal flicker!
float ign(vec2 fragCoord) {
  return fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
}

void main() {
  float camAltKm = uCamPosAlt.w;
  if (uFlags.y < 0.5 || camAltKm > 65.0 || uFlags.z > 0.45) {
    fragColor = vec4(0.0);
    return;
  }

  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(
    uCamFwdFov.xyz
    + uCamRightAspect.xyz * (ndc.x * uCamFwdFov.w * uCamRightAspect.w)
    + uCamUpPad.xyz * (ndc.y * uCamFwdFov.w)
  );

  bool isSky;
  float tSceneKm = readDistKm(vUv, rd, isSky);
  vec3 camUp = uPlanetUpTime.xyz;
  vec3 roKm = camUp * (ATMO_RE + max(camAltKm, 0.005));

  float mobile = uOriginModMobile.w;
  float timeSec = uPlanetUpTime.w;
  vec3 sunDir = uSunDirInt.xyz;
  float sunInt = uSunDirInt.w;

  float cosT = dot(rd, sunDir);
  float phase3 = cloudPhase3(cosT);
  float sunH = dot(camUp, sunDir);
  float mu0 = max(sunH, 0.04);
  vec3 sunCol = sampleTransmittance(uTransmittanceLut, ATMO_RE + 2.8, sunH) * sunInt * 0.14;
  vec3 ambCol = sampleMultiScatter(uMultiScatterLut, ATMO_RE + 2.8, sunH) * sunInt * 0.44;
  // The sun sets on the cloud deck a few degrees after the ground; past that only sky glow remains
  sunCol *= smoothstep(-0.075, 0.0, sunH);
  ambCol += NIGHT_AMB * smoothstep(0.05, -0.12, sunH) * 1.6;
  vec3 groundBounce = ambCol * vec3(0.42, 0.46, 0.36) * smoothstep(-0.08, 0.25, sunH)
                    + mix(vec3(0.020, 0.040, 0.075), vec3(0.060, 0.018, 0.070), 0.5) * uCity.x * smoothstep(0.10, -0.08, sunH);

  // High-altitude icy cirrus streaks (10.5 km) behind cumulus deck
  float altFadeAll = 1.0 - smoothstep(42.0, 64.0, camAltKm);
  float tCirrus;
  vec4 cirrus = evalCirrusLayer(roKm, rd, tSceneKm, sunDir, camUp, timeSec, sunCol, ambCol, phase3, tCirrus);

  const float R_BOT = ATMO_RE + 1.6;
  const float R_TOP = ATMO_RE + 4.2;
  vec2 hitTop = atmoRaySphere(roKm, rd, R_TOP);
  vec2 hitBot = atmoRaySphere(roKm, rd, R_BOT);

  float t0 = -1.0;
  float t1 = -1.0;
  if (hitTop.y > 0.0) {
    if (camAltKm < 1.6) {
      if (hitBot.y > 0.0) { t0 = max(hitBot.y, 0.0); t1 = hitTop.y; }
    } else if (camAltKm <= 4.2) {
      t0 = 0.0;
      t1 = (hitBot.x > 0.0) ? min(hitBot.x, hitTop.y) : hitTop.y;
    } else {
      t0 = max(hitTop.x, 0.0);
      t1 = (hitBot.x > 0.0) ? hitBot.x : hitTop.y;
    }
    t1 = min(t1, min(tSceneKm, t0 + 44.0));
  }

  vec3 lightSum = vec3(0.0);
  float trans = 1.0;

  if (t1 > t0 + 0.05) {
    int steps = (mobile > 0.5) ? 18 : int(mix(18.0, 32.0, clamp((t1 - t0) / 12.0, 0.0, 1.0)));
    float span = t1 - t0;
    float jitter = ign(gl_FragCoord.xy);
    float tPrev = t0;

    for (int i = 0; i < 40; i++) {
      if (i >= steps || trans < 0.02) break;
      float sNext = float(i + 1) / float(steps);
      float tNext = t0 + span * (0.48 * sNext + 0.52 * sNext * sNext);
      float dt = tNext - tPrev;
      float t = tPrev + dt * jitter;
      tPrev = tNext;
      vec3 p = roKm + rd * t;
      int detail = (mobile > 0.5) ? 1 : ((t < 14.0) ? 3 : 2);
      float dens = sampleCloudDensity(p, timeSec, detail);
      if (dens > 0.002) {
        // Widening cone optical depth toward sun (sharp local silver linings + bulk self-shadow!)
        float odSun = sampleCloudDensity(p + sunDir * 0.16, timeSec, min(detail, 1)) * 0.30
                    + sampleCloudDensity(p + sunDir * 0.55, timeSec, 0) * 0.55
                    + sampleCloudDensity(p + sunDir * 1.50, timeSec, 0) * 0.95;
        float tauSun = odSun * 3.2;
        float hFrac = clamp((length(p) - R_BOT) / 2.6, 0.0, 1.0);
        float tauUp = (1.0 - hFrac) * dens * 3.8;
        float tauDown = hFrac * dens * 3.8;

        // Single scattering (3-lobe HG silver lining) + Monte-Carlo multiple scattering + sky/ground diffusion!
        float single = exp(-tauSun) * phase3 * 9.5;
        float multi  = sunMultipleScat(tauSun, tauUp, tauDown, mu0) * 11.0;
        vec3 skyDiff = ambCol * skyShareScat(tauUp, tauDown)
                     + groundBounce * skyShareScat(tauDown, tauUp);
        vec3 scat = sunCol * (single + multi) + skyDiff;

        float stepExt = dens * dt * 4.2;
        float stepTrans = exp(-stepExt);
        lightSum += trans * scat * (1.0 - stepTrans);
        trans *= stepTrans;
      }
    }
  }

  // Distance horizon fade for cumulus + composite delicate high-altitude cirrus behind cumulus!
  float distFade = (t0 >= 0.0) ? exp(-t0 * 0.017) * altFadeAll : 0.0;
  vec3 cumLight = lightSum * distFade;
  float cumAlpha = clamp((1.0 - trans) * distFade, 0.0, 1.0);
  float cumTrans = 1.0 - cumAlpha;

  vec3 outLight = cumLight + cumTrans * cirrus.rgb * altFadeAll;
  float outAlpha = clamp(cumAlpha + cumTrans * cirrus.a * altFadeAll, 0.0, 1.0);
  fragColor = vec4(outLight, outAlpha);
}
"#
    )
}

/// Aerial-perspective froxel atlas (Hillaire-style). Slice `k` stores the integral out to
/// `500 km * ((k + 1) / 16)^3`; lower half = in-scattered light, upper half = transmittance.
pub fn aerial_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec2 px = floor(gl_FragCoord.xy);
  float slice = floor(px.x / 64.0);
  bool upper = px.y >= 48.0;
  vec2 cell = vec2(px.x - slice * 64.0, upper ? px.y - 48.0 : px.y);
  vec2 ndc = cell / vec2(63.0, 47.0) * 2.0 - 1.0;
  vec3 rd = normalize(
    uCamFwdFov.xyz
    + uCamRightAspect.xyz * (ndc.x * uCamFwdFov.w * uCamRightAspect.w)
    + uCamUpPad.xyz * (ndc.y * uCamFwdFov.w)
  );
  float s = (slice + 1.0) / 16.0;
  vec3 roKm = uPlanetUpTime.xyz * (ATMO_RE + uCamPosAlt.w);
  vec3 trans;
  vec3 lum = integrateAtmosphere(uTransmittanceLut, uMultiScatterLut, roKm, rd, 500.0 * s * s * s,
                                 uSunDirInt.xyz, uSunDirInt.w, 8, trans);
  fragColor = vec4(upper ? trans : lum, 1.0);
}
"#
    )
}

/// Northern lights and rainbows.
const SKY_SHOW_GLSL: &str = r#"
float shH(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float shN(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(shH(i), shH(i + vec2(1, 0)), f.x), mix(shH(i + vec2(0, 1)), shH(i + vec2(1, 1)), f.x), f.y);
}
vec3 aurora(vec3 rd, vec3 up, float t) {
  float el = dot(rd, up);
  if (el < 0.04) return vec3(0.0);
  vec3 e = normalize(cross(vec3(0.0, 1.0, 0.0), up)), n = cross(up, e);
  vec2 dir = vec2(dot(rd, e), dot(rd, n)) / el;
  vec3 sum = vec3(0.0);
  float jit = shH(gl_FragCoord.xy + fract(t) * 61.0);
  for (int i = 0; i < 18; i++) {
    float h = (float(i) + jit) / 18.0;
    vec2 p = dir * (1.0 + h * 0.75);
    float bend = shN(p * 0.55 + t * 0.012) * 3.2 + shN(p * 1.6 - t * 0.02) * 0.9;
    float s = abs(sin(p.y * 1.15 + bend + p.x * 0.25));
    float sheet = pow(1.0 - s, 9.0);
    float rays = 0.45 + 0.75 * shN(vec2(p.x * 9.0 + bend * 5.0, t * 0.25));
    vec3 c = mix(vec3(0.10, 1.0, 0.42), vec3(0.62, 0.14, 0.85), smoothstep(0.25, 0.95, h));
    sum += c * sheet * rays * exp(-h * 2.4) * smoothstep(0.0, 0.08, h);
  }
  return sum * 0.055 * smoothstep(0.04, 0.22, el);
}
vec3 rainbow(vec3 rd, vec3 sunDir) {
  float a = degrees(acos(clamp(dot(rd, -sunDir), -1.0, 1.0)));
  float x = (a - 40.4) / 2.0, y = (54.0 - a) / 3.4;
  vec3 c = vec3(smoothstep(0.55, 0.85, x) * smoothstep(1.25, 0.95, x), smoothstep(0.20, 0.55, x) * smoothstep(1.0, 0.65, x), smoothstep(-0.15, 0.20, x) * smoothstep(0.60, 0.25, x));
  vec3 c2 = vec3(smoothstep(0.55, 0.85, y) * smoothstep(1.25, 0.95, y), smoothstep(0.20, 0.55, y) * smoothstep(1.0, 0.65, y), smoothstep(-0.15, 0.20, y) * smoothstep(0.60, 0.25, y));
  return c + c2 * 0.28 + 0.10 * smoothstep(41.0, 36.0, a);
}
"#;

pub fn composite_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uSceneColor;\n\
         uniform sampler2D uDepthTex;\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform sampler2D uSkyViewLut;\n\
         uniform sampler2D uCloudTex;\n\
         uniform sampler2D uBloomTex;\n\
         uniform sampler2D uAerialTex;\nuniform vec4 uMist;\nuniform vec4 uSkyShow;\n\
         in vec2 vUv;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{SKY_SHOW_GLSL}\n{}",
        r#"
float readLinearDistKm(vec2 uv, vec3 rd, out bool isSky) {
  float d = textureLod(uDepthTex, uv, 0.0).r;
  bool revZ = uProjParams.z > 0.5;
  isSky = revZ ? (d <= 1e-12) : (d >= 1.0 - 1e-6);
  if (isSky) return 1e9;
  float n = uProjParams.x;
  float f = uProjParams.y;
  float viewZ = revZ
    ? (n * f) / max(n + d * (f - n), 1e-7)
    : (n * f) / max(f - d * (f - n), 1e-7);
  float cosRay = max(dot(rd, uCamFwdFov.xyz), 1e-4);
  return (viewZ / cosRay) * 0.001;
}

vec3 aerialTap(float slice, float row) {
  vec2 uv = (vec2(slice * 64.0, row * 48.0) + 0.5 + vUv * vec2(63.0, 47.0)) / vec2(1024.0, 96.0);
  return textureLod(uAerialTex, uv, 0.0).rgb;
}

// Neon-lit street haze: exponential ground layer integrated analytically along the view ray
vec4 cityHaze(vec3 rd, float tKm, vec3 camUp, float night) {
  float H = 0.060;
  float h0 = max(uCamPosAlt.w - uCity.y, 0.002);
  float dy = dot(rd, camUp);
  float t = min(tKm, 6.0);
  float k = dy / H;
  float path = (abs(k * t) < 1e-3) ? t : (1.0 - exp(-clamp(k * t, -40.0, 40.0))) / k;
  float od = exp(-h0 / H) * path * mix(0.5, 3.0, night);
  float a = (1.0 - exp(-max(od, 0.0))) * uCity.x;
  // Colour drifts between cyan and magenta districts with heading
  float hue = 0.5 + 0.5 * sin(dot(rd, uCamRightAspect.xyz) * 1.3 + dot(uCamFwdFov.xyz, vec3(5.1, 3.7, 4.3)) + uPlanetUpTime.w * 0.01);
  // Densest and brightest low down between the towers, fading to navy above the roofs
  float low = exp(-max(h0 + dy * min(t, 0.6), 0.0) / 0.06);
  vec3 neon = mix(vec3(0.022, 0.090, 0.210), vec3(0.150, 0.034, 0.185), hue * 0.80) * (0.9 + 2.6 * low);
  vec3 smog = vec3(0.42, 0.42, 0.50) * max(dot(camUp, uSunDirInt.xyz) + 0.10, 0.0);
  return vec4(mix(smog, neon, night), a * mix(0.55, 0.88, night));
}

vec3 agxPunchy(vec3 val) {
  const mat3 agx_mat = mat3(
    0.842479062253094,  0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772,  0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104
  );
  const mat3 agx_mat_inv = mat3(
     1.19687900512017,  -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417,   -0.0980434501171241,
    -0.0990297440797205,-0.0989611768448433,  1.15107367264116
  );
  val = agx_mat * max(val, vec3(1e-6));
  val = clamp(log2(val), -12.47393, 4.026069);
  val = (val + 12.47393) / 16.5;
  vec3 x2 = val * val;
  vec3 x4 = x2 * x2;
  val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4 - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
  float luma = dot(val, vec3(0.2126, 0.7152, 0.0722));
  val = luma + 1.18 * (pow(max(val, vec3(0.0)), vec3(1.16)) - luma);
  return clamp(agx_mat_inv * val, 0.0, 1.0);
}

void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(
    uCamFwdFov.xyz
    + uCamRightAspect.xyz * (ndc.x * uCamFwdFov.w * uCamRightAspect.w)
    + uCamUpPad.xyz * (ndc.y * uCamFwdFov.w)
  );

  vec3 col = texture(uSceneColor, vUv).rgb;
  bool isSky;
  float tSceneKm = readLinearDistKm(vUv, rd, isSky);

  vec3 camUp = uPlanetUpTime.xyz;
  float camAltKm = uCamPosAlt.w;
  vec3 sunDir = uSunDirInt.xyz;
  float sunInt = uSunDirInt.w;
  float mobile = uOriginModMobile.w;
  float underwaterDepthM = uFlags.z;
  vec3 roKm = camUp * (ATMO_RE + camAltKm);

  if (uFlags.x > 0.5 && underwaterDepthM < 0.45) {
    bool beyondAtmo = isSky || (camAltKm < 90.0 && tSceneKm > 500.0);
    if (beyondAtmo) {
      vec2 tAtmo = atmoRaySphere(roKm, rd, ATMO_RA);
      if (tAtmo.y > 0.0) {
        if (camAltKm < 90.0) {
          vec3 skyLum = textureLod(uSkyViewLut, skyDirToUv(rd, camUp, sunDir), 0.0).rgb;
          vec2 tPlanet = atmoRaySphere(roKm, rd, ATMO_RE);
          vec3 trans = (tPlanet.x > 0.0) ? vec3(0.0) : sampleTransmittance(uTransmittanceLut, ATMO_RE + max(camAltKm, 0.002), dot(rd, camUp));
          if (isSky) {
            float skyLuma = dot(skyLum, vec3(0.2126, 0.7152, 0.0722));
            float isSunDisc = smoothstep(2.0, 4.5, max(col.r, max(col.g, col.b)));
            float bgVis = mix(exp(-skyLuma * 22.0), 1.0, isSunDisc);
            float sunCos = max(dot(rd, sunDir), 0.0);
            vec3 sunCorona = trans * vec3(1.0, 0.90, 0.72)
              * (pow(sunCos, 96.0) * 0.55 + pow(sunCos, 16.0) * 0.055)
              * smoothstep(-0.08, 0.06, dot(camUp, sunDir));
            col = col * trans * bgVis + skyLum + sunCorona;
          } else {
            col = col * trans + skyLum;
          }
        } else {
          vec3 trans;
          int limbSteps = (mobile > 0.5) ? 12 : 24;
          vec3 skyLum = integrateAtmosphere(uTransmittanceLut, uMultiScatterLut, roKm, rd, 1e7, sunDir, sunInt, limbSteps, trans);
          col = col * trans + skyLum;
        }
      }
    } else {
      vec3 atmoT = vec3(1.0);
      vec3 atmoIn = vec3(0.0);
      // From high up all the haze lies at the far end of the ray, where the slices are thick
      float direct = smoothstep(26.0, 34.0, camAltKm);
      if (direct > 0.0) {
        atmoIn = integrateAtmosphere(uTransmittanceLut, uMultiScatterLut, roKm, rd, tSceneKm, sunDir, sunInt, (mobile > 0.5) ? 6 : 8, atmoT);
      }
      if (direct < 1.0) {
        vec3 nearIn, nearT;
        float z = 16.0 * pow(clamp(tSceneKm / 500.0, 0.0, 1.0), 1.0 / 3.0) - 1.0;
        if (z < 0.0) {
          // Optical depth is linear in distance inside the first slice, not in slice coordinate
          float f = (z + 1.0) * (z + 1.0) * (z + 1.0);
          nearIn = aerialTap(0.0, 0.0) * f;
          nearT = mix(vec3(1.0), aerialTap(0.0, 1.0), f);
        } else {
          float k = min(floor(z), 14.0);
          float f = z - k;
          nearIn = mix(aerialTap(k, 0.0), aerialTap(k + 1.0, 0.0), f);
          nearT = mix(aerialTap(k, 1.0), aerialTap(k + 1.0, 1.0), f);
        }
        atmoIn = mix(nearIn, atmoIn, direct);
        atmoT = mix(nearT, atmoT, direct);
      }
      // From orbit, thin the veil over the disc centre (limb glow untouched) so land & ocean keep their colour
      if (camAltKm > 15.0) {
        float facing = smoothstep(0.10, 0.75, dot(normalize(roKm + rd * tSceneKm), -rd));
        atmoIn *= 1.0 - 0.66 * facing * smoothstep(15.0, 90.0, camAltKm);
      }
      col = col * atmoT + atmoIn;
    }
  }

  if (uCity.x > 0.01 && underwaterDepthM < 0.45) {
    vec4 hz = cityHaze(rd, isSky ? 1e3 : tSceneKm, camUp, smoothstep(0.16, -0.06, dot(camUp, sunDir)));
    // Bright signs and windows burn through the haze
    float lum = max(col.r, max(col.g, col.b));
    col = mix(col, hz.rgb, hz.a * (1.0 - 0.45 * smoothstep(0.35, 1.6, lum)));
  }

  if (uSkyShow.x > 0.01 && isSky && uFlags.z < 0.45 && uCamPosAlt.w < 60.0) col += aurora(rd, camUp, uPlanetUpTime.w) * uSkyShow.x;

  // Composite low-res Volumetric Cumulus Clouds with 4-tap soft tent filter (zero dither stripes!)
  if (uFlags.y > 0.5 && camAltKm < 110.0 && underwaterDepthM < 0.45) {
    vec2 ct = 0.45 / max(vec2(textureSize(uCloudTex, 0)), vec2(1.0));
    vec4 cloud = 0.25 * (
      textureLod(uCloudTex, vUv + vec2(-ct.x, -ct.y), 0.0) +
      textureLod(uCloudTex, vUv + vec2( ct.x, -ct.y), 0.0) +
      textureLod(uCloudTex, vUv + vec2(-ct.x,  ct.y), 0.0) +
      textureLod(uCloudTex, vUv + vec2( ct.x,  ct.y), 0.0)
    );
    // What stands below the clouds is in front of them: gaps between leaves must not spill onto the leaves
    float under = 1.4 - camAltKm;
    if (!isSky && under > 0.0 && tSceneKm * max(dot(rd, camUp), 0.0) < under * 0.9 && tSceneKm < 30.0) cloud = vec4(0.0);
    col = col * clamp(1.0 - cloud.a, 0.0, 1.0) + cloud.rgb;
  }

  // Rain, snow, sand and mist between us and what we see; the layer thins out upwards
  if (uMist.w > 0.005 && underwaterDepthM < 0.45) {
    float H = max(uSkyShow.w, 0.02), h0 = max(uCamPosAlt.w - uCity.y, 0.0);
    float t = isSky ? 12.0 : min(tSceneKm, 12.0);
    float k = dot(rd, camUp) / H;
    // No thicker below the ground we stand over than on it: valleys must not fill up
    float t1 = k < 0.0 ? min(t, h0 / (-k * H)) : t;
    float path = abs(k * t1) < 1e-3 ? t1 : (1.0 - exp(-clamp(k * t1, -30.0, 30.0))) / k;
    float veil = 1.0 - exp(-uMist.w * (exp(-h0 / H) * max(path, 0.0) + t - t1));
    float toSun = pow(max(dot(rd, sunDir), 0.0), 8.0);
    col = mix(col, uMist.rgb * (sunInt * 0.045) * (0.75 + 0.9 * toSun), veil);
  }
  if (uSkyShow.y > 0.01 && underwaterDepthM < 0.45) col += rainbow(rd, sunDir) * uSkyShow.y * 0.16 * (isSky ? 1.0 : smoothstep(0.15, 1.5, tSceneKm));
  if (uSkyShow.z > 0.01) col += vec3(0.55, 0.65, 0.95) * uSkyShow.z * (isSky ? 0.75 : 0.10);

  // Beer-Lambert Underwater Optics
  if (underwaterDepthM > 0.01) {
    float distM = isSky ? 600.0 : min(tSceneKm * 1000.0, 600.0);
    vec3 waterTrans = exp(-distM * vec3(0.048, 0.014, 0.0072));
    float sunDay = smoothstep(-0.12, 0.18, dot(camUp, sunDir));
    vec3 depthAtten = exp(-underwaterDepthM * vec3(0.026, 0.0090, 0.0045));
    float lookUp = smoothstep(-0.35, 0.85, dot(rd, camUp));
    vec3 shallowFog = mix(vec3(0.012, 0.145, 0.215), vec3(0.065, 0.39, 0.46), lookUp);
    vec3 deepFog = mix(vec3(0.001, 0.006, 0.018), vec3(0.004, 0.025, 0.056), lookUp);
    vec3 fogCol = mix(deepFog, shallowFog, depthAtten) * (0.08 + 0.92 * sunDay);
    float sunShaft = pow(max(dot(rd, sunDir), 0.0), 7.0) * smoothstep(-0.05, 0.65, dot(rd, camUp));
    vec3 godRays = vec3(0.16, 0.58, 0.66) * sunShaft * exp(-underwaterDepthM / 45.0) * sunDay * (1.0 - waterTrans.b);
    col = mix(col, col * waterTrans + fogCol * (1.0 - waterTrans) + godRays, smoothstep(0.0, 0.40, underwaterDepthM));
  }

  // Single-Pass Filmic AgX Punchy Tonemapping + Karis HDR Bloom + 1/255 IGN Sky Anti-Banding Dither!
  float spaceT = smoothstep(40.0, 600.0, camAltKm);
  vec3 bloom = texture(uBloomTex, vUv).rgb;
  col += bloom * mix(0.055, 0.085, spaceT);
  col = agxPunchy(max(col, vec3(0.0)) * mix(1.18, 0.90, spaceT) * uFlags.w);
  // Display-space grade: gentle S-curve + saturation (AgX alone reads flat and grey)
  col = mix(col, col * col * (3.0 - 2.0 * col), 0.42);
  col = max(mix(vec3(dot(col, vec3(0.2126, 0.7152, 0.0722))), col, 1.16), vec3(0.0));
  vec2 centered = vUv * 2.0 - 1.0;
  col *= clamp(1.0 - dot(centered, centered) * 0.055, 0.86, 1.0);
  float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
  fragColor = vec4(clamp(col + dither / 255.0, 0.0, 1.0), 1.0);
}
"#
    )
}

/// Karis-Weighted 13-Tap Jimenez HDR Bloom Downsample (lightweightvk_ai `codeBloomCompute`):
/// mode 0 = bright-pass + Karis luminance weighting (zero single-pixel specular fireflies!)
/// mode 1 = standard 13-tap filter down the pyramid.
pub fn bloom_down_fs() -> String {
    r#"#version 300 es
precision highp float;
uniform sampler2D uSrcTex;
uniform int uMode;
in vec2 vUv;
out vec4 fragColor;

float karisW(vec3 a, vec3 b, vec3 c, vec3 d) {
  float l = dot(a + b + c + d, vec3(0.25 * 0.2126, 0.25 * 0.7152, 0.25 * 0.0722));
  return 1.0 / (1.0 + l);
}

vec3 tapPrefilter(vec2 uv) {
  vec3 c = max(texture(uSrcTex, clamp(uv, vec2(0.0), vec2(1.0))).rgb, vec3(0.0));
  if (uMode == 0) {
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    // Soft knee above 0.85 linear HDR so sun, ocean glitter, snow & bright clouds bloom softly
    float soft = smoothstep(0.85, 2.25, l);
    c = min(c * soft, vec3(18.0));
  }
  return c;
}

void main() {
  vec2 d = 1.0 / max(vec2(textureSize(uSrcTex, 0)), vec2(1.0));
  vec3 a = tapPrefilter(vUv + d * vec2(-2.0, -2.0));
  vec3 b = tapPrefilter(vUv + d * vec2( 0.0, -2.0));
  vec3 e = tapPrefilter(vUv + d * vec2( 2.0, -2.0));
  vec3 f = tapPrefilter(vUv + d * vec2(-2.0,  0.0));
  vec3 g = tapPrefilter(vUv);
  vec3 h = tapPrefilter(vUv + d * vec2( 2.0,  0.0));
  vec3 i = tapPrefilter(vUv + d * vec2(-2.0,  2.0));
  vec3 j = tapPrefilter(vUv + d * vec2( 0.0,  2.0));
  vec3 k = tapPrefilter(vUv + d * vec2( 2.0,  2.0));
  vec3 l = tapPrefilter(vUv + d * vec2(-1.0, -1.0));
  vec3 m = tapPrefilter(vUv + d * vec2( 1.0, -1.0));
  vec3 n = tapPrefilter(vUv + d * vec2(-1.0,  1.0));
  vec3 o = tapPrefilter(vUv + d * vec2( 1.0,  1.0));

  vec3 col;
  if (uMode == 0) {
    float wc = karisW(l, m, n, o);
    float w0 = karisW(a, b, f, g);
    float w1 = karisW(b, e, g, h);
    float w2 = karisW(f, g, i, j);
    float w3 = karisW(g, h, j, k);
    col = (wc * 0.5 * (l + m + n + o)
         + 0.125 * (w0 * (a + b + f + g) + w1 * (b + e + g + h) + w2 * (f + g + i + j) + w3 * (g + h + j + k)))
        / max(4.0 * (wc * 0.5 + 0.125 * (w0 + w1 + w2 + w3)), 1e-4);
  } else {
    col = (l + m + n + o) * 0.125 + (a + e + i + k) * 0.03125 + (b + f + h + j) * 0.0625 + g * 0.125;
  }
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    .to_string()
}

/// 9-Tap 3x3 Tent Filter HDR Bloom Upsample (rendered with additive blending GL_ONE, GL_ONE!).
pub fn bloom_up_fs() -> String {
    r#"#version 300 es
precision highp float;
uniform sampler2D uSrcTex;
in vec2 vUv;
out vec4 fragColor;

void main() {
  vec2 d = 1.0 / max(vec2(textureSize(uSrcTex, 0)), vec2(1.0));
  vec3 c = (
    texture(uSrcTex, vUv + vec2(-d.x, -d.y)).rgb +
    2.0 * texture(uSrcTex, vUv + vec2(0.0, -d.y)).rgb +
    texture(uSrcTex, vUv + vec2( d.x, -d.y)).rgb +
    2.0 * texture(uSrcTex, vUv + vec2(-d.x, 0.0)).rgb +
    4.0 * texture(uSrcTex, vUv).rgb +
    2.0 * texture(uSrcTex, vUv + vec2( d.x, 0.0)).rgb +
    texture(uSrcTex, vUv + vec2(-d.x,  d.y)).rgb +
    2.0 * texture(uSrcTex, vUv + vec2(0.0,  d.y)).rgb +
    texture(uSrcTex, vUv + vec2( d.x,  d.y)).rgb
  ) * (1.0 / 16.0);
  fragColor = vec4(max(c, vec3(0.0)), 1.0);
}
"#
    .to_string()
}

/// 3D Wind-Animated Instanced 3-Blade Grass Tuft Vertex Shader (fast GPU vertex-lit atmosphere & cloud shadows!).
/// Hoisting transmittance/multiscatter LUTs + cloud shadows from fragment -> vertex makes grass ~5x faster on GPU!
pub fn grass_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec4 aBlade;\n\
         layout(location = 1) in vec4 iPosH;\n\
         layout(location = 2) in vec4 iParams;\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform float uGrassMaxDist;\n\
         uniform vec2 uGrassNear; // splats or thin blades keep to this side of it; second below zero: these are the thin blades\n\
         uniform vec3 uGrassShift; // where the places of the tufts count from\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vColor;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vHeight;\nout float vBend;\nout float vFlower;\nout vec2 vBladeUv;\nout float vFadeAlpha;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 up = uPlanetUpTime.xyz;
  vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, up));
  vec3 north = cross(up, east);

  // Fast view-frustum behind-camera rejection (skips ~60% of 360-deg ring vertices immediately!)
  vec3 foot = iPosH.xyz + uGrassShift;
  vec3 toTuft = foot - uCamPosAlt.xyz;
  float dist = length(toTuft);
  bool fine = uGrassNear.y < 0.0;
  if (dist > 3.0 && dot(toTuft, uCamFwdFov.xyz) < -3.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  // Nested-layer per-tuft staggered fade (`iParams.y = fadeMaxM`, strictly inside CPU layer radius!)
  // Blend horizontal ground distance so low scenic overlooks (`agl 10..60m`) keep dense foreground meadows!
  float maxD = max(uGrassMaxDist, 60.0);
  float fadeMax = min(max(iParams.y, 10.0), maxD);
  float horizDist = length(toTuft - up * dot(toTuft, up));
  float fadeDist = mix(horizDist, dist, 0.35);
  float distFade = (1.0 - smoothstep(fadeMax * 0.56, fadeMax, fadeDist)) * (uGrassNear.y > 0.0 ? smoothstep(uGrassNear.x, uGrassNear.y, dist) : 1.0);
  if (fine) distFade = 1.0 - smoothstep(uGrassNear.x, -uGrassNear.y, dist);
  if (distFade <= 0.008) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float xSide = aBlade.x;
  float t = aBlade.y;
  float subAng = aBlade.z;
  bool isCenterStalk = (aBlade.w < 0.0);
  float hMul = abs(aBlade.w);
  float rot = iParams.x + subAng;
  float moist = iParams.z;
  float flower = (isCenterStalk && dist < 68.0) ? iParams.w : 0.0;
  bool hasBloom = (flower > 0.01 && t > 0.62);

  // Continuous perspective-compensated blade width & tuft spread (ZERO ring boundary size jumps!)
  float tuftRad = isCenterStalk ? 0.0 : (0.16 + 0.36 * smoothstep(14.0, 155.0, dist) + 0.55 * smoothstep(140.0, 420.0, dist));
  vec3 bladeFwd = east * cos(rot) + north * sin(rot);
  vec3 bladeSide = cross(up, bladeFwd);
  // Thin blades: two numbers of their own; fewer and wider ones farther off
  float own = fract(sin(subAng * 37.7 + iParams.x * 13.1) * 43758.5453), sort = fract(own * 91.7);
  float thin = smoothstep(7.0, 22.0, dist);
  if (fine) {
    if (!isCenterStalk && fract(own * 57.3) > 1.0 - 0.55 * thin) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
    tuftRad = isCenterStalk ? 0.0 : sqrt(sort) * (moist > 1.5 ? 0.24 : mix(0.28, 0.50, moist)); // in dry country they stand in clumps
  }
  vec3 basePos = foot + bladeFwd * tuftRad;
  if (fine) {
    // Along the fall of the ground
    float sx = floor(iParams.y / 4.0) / 100.0 - 1.0, sz = mod(iParams.y, 4.0) - 1.0;
    basePos += up * ((sx * cos(rot) + sz * sin(rot)) * tuftRad - 0.03);
  }

  float widthRnd = fract(sin(iParams.x * 53.1 + iPosH.w * 29.7) * 43758.5453);
  float baseW = 0.068 + 0.030 * widthRnd;
  float distW = 1.0 + 3.2 * smoothstep(12.0, 155.0, dist) + 4.5 * smoothstep(140.0, 420.0, dist);
  float distH = 1.0 + 0.45 * smoothstep(18.0, 150.0, dist);
  float taper = hasBloom
    ? (1.0 + 1.05 * sin(clamp((t - 0.62) / 0.38, 0.0, 1.0) * ATMO_PI))
    : (1.0 - 0.80 * t * t);
  float widthM = baseW * distW * taper;
  float along = t;
  if (fine) {
    widthM = hasBloom ? 0.050 * taper : (0.010 + 0.008 * sort) * (1.0 + 1.9 * thin) * (1.0 - 0.88 * t * t);
    // The flower is as high as it is wide
    if (hasBloom) along = 0.64 + (t - 0.64) * 0.26;
  }
  // Keep blade height mostly stable during dither fade-in so grass dissolves seamlessly instead of popping up!
  float heightM = iPosH.w * hMul * distH * (hasBloom ? 1.04 : 1.0) * mix(0.72, 1.0, distFade);
  if (fine) heightM = iPosH.w * hMul * (isCenterStalk ? 1.0 : 0.55 + 0.75 * own);

  // Compute exact same flowing downwind gust wave as `earth_fs`!
  vec3 dp = basePos + uOriginModMobile.xyz;
  vec2 surfXY = vec2(dot(dp, east), dot(dp, north));
  float timeSec = uPlanetUpTime.w;
  float gust = evalWindGust(surfXY, timeSec);
  float flutter = 0.09 * sin(timeSec * 3.2 + rot * 4.3 + surfXY.x * 0.8);
  vec3 windDir = normalize(east * 0.84 + north * 0.54);

  vec3 toCam = normalize(uCamPosAlt.xyz - basePos);
  vec3 camSide = normalize(cross(up, toCam));
  vec3 spanDir = normalize(mix(bladeSide, camSide, hasBloom ? 0.78 : 0.48));

  float bendAmt = clamp(0.32 + 0.82 * gust + flutter + (isCenterStalk ? 0.0 : 0.16), 0.12, 1.25);
  vec3 bendDir = normalize(bladeFwd * 0.36 + windDir * (0.64 + 0.65 * gust));
  if (fine) {
    bendAmt = clamp(bendAmt + 0.9 * (sort - 0.45), 0.08, 1.45);
    bendDir = normalize(bladeFwd * 0.95 + windDir * (0.20 + 0.75 * gust));
  }
  float arcAngle = bendAmt * along;
  float arcH = (arcAngle > 1e-3) ? (sin(arcAngle) / arcAngle) * along * heightM : along * heightM;
  float arcY = cos(arcAngle * 0.82) * along * heightM;
  float bendHoriz = (1.0 - cos(arcAngle)) * heightM * 0.82;

  vec3 wPos = basePos
            + spanDir * (xSide * widthM * 0.5)
            + up * arcY
            + bendDir * (bendHoriz + 0.14 * arcH * along);

  vec3 tangent = normalize(bendDir * sin(arcAngle) + up * cos(arcAngle));
  vec3 bladeN = normalize(cross(bladeSide, tangent) + bladeSide * (xSide * 0.45));
  if (dot(bladeN, up) < 0.0) bladeN = -bladeN;
  vec3 N = normalize(mix(bladeN, up, fine ? 0.50 : smoothstep(10.0, 44.0, dist)));

  // Hoist atmosphere LUTs + drifting cloud shadow to vertex stage (5x faster fragment shading!)
  float camAltKm = uCamPosAlt.w;
  vec3 sunDir = uSunDirInt.xyz;
  vec3 roKm = up * (ATMO_RE + max(camAltKm, 0.005)) + (wPos - uCamPosAlt.xyz) * 0.001;
  float rKm = length(roKm);
  float sunH = dot(up, sunDir);
  vec3 sunIrrad = sampleTransmittance(uTransmittanceLut, rKm, sunH) * uSunDirInt.w * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunDirInt.w;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, timeSec, uFlags.y, camAltKm);

  vec3 baseLush = vec3(0.115, 0.225, 0.056);
  vec3 tipLush  = vec3(0.285, 0.415, 0.105);
  vec3 baseDry  = vec3(0.200, 0.205, 0.075);
  vec3 tipDry   = vec3(0.395, 0.380, 0.142);
  vec3 baseCol = mix(baseDry, baseLush, moist);
  vec3 tipCol  = mix(tipDry, tipLush, moist);
  // Straw of dry country and the sparse turf of cold one, in the colours that `lowLight` gives them afar
  if (moist > 1.5) {
    bool straw = moist < 3.5;
    float m = straw ? moist - 2.0 : moist - 4.0;
    baseCol = straw ? vec3(0.285, 0.235, 0.105) : mix(vec3(0.185, 0.140, 0.060), vec3(0.140, 0.140, 0.055), m);
    tipCol = straw ? mix(vec3(0.590, 0.490, 0.255), vec3(0.500, 0.450, 0.205), m) : mix(vec3(0.375, 0.275, 0.115), vec3(0.300, 0.290, 0.110), m);
    vec3 pale = straw ? vec3(0.490, 0.430, 0.185) : vec3(0.360, 0.325, 0.155);
    float far = 0.7 * smoothstep(10.0, 60.0, dist);
    baseCol = mix(baseCol, pale * 0.85, far);
    tipCol = mix(tipCol, pale * 1.1, far);
  }
  float varTint = 0.88 + 0.24 * fract(sin(rot * 17.3) * 43758.5453);
  vec3 col = mix(baseCol, tipCol, smoothstep(0.0, 0.90, t)) * varTint;
  // A dead one here and there
  if (fine && fract(own * 23.9) > 0.90) col = mix(col, vec3(0.430, 0.355, 0.165), 0.75);
  if (hasBloom) {
    vec3 flCol = (flower < 0.42) ? vec3(0.98, 0.80, 0.08)
               : ((flower < 0.78) ? vec3(0.98, 0.97, 0.93) : vec3(0.80, 0.46, 0.90));
    col = mix(col, flCol, smoothstep(0.64, 0.74, t));
  }

  vWorld = wPos;
  vNormal = N;
  vColor = col;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.07 + 0.93 * dayAmt) + nightLight(N, dayAmt);
  vHeight = t;
  vBend = bendAmt;
  vFlower = (flower > 0.01) ? flower : 0.0;
  vBladeUv = vec2(xSide, t);
  vFadeAlpha = distFade;
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// Ultra-Fast 3D Grass Fragment Shader (ported from `lightweightvk_ai` `codeGrassFS`):
/// Pure ALU + 1 shadow map lookup (atmosphere & cloud shadow hoisted to `grass_vs`!)
pub fn grass_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vColor;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vHeight;\nin float vBend;\nin float vFlower;\nin vec2 vBladeUv;\nin float vFadeAlpha;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  // Smooth screen-space IGN dither fade across nested grass layers (ZERO sudden mid-distance popping!)
  if (vFadeAlpha < 0.995) {
    float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    if (dither >= vFadeAlpha) discard;
  }

  vec3 up = uPlanetUpTime.xyz;
  vec3 sunDir = uSunDirInt.xyz;
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  float dist = distance(uCamPosAlt.xyz, vWorld);

  // Delicate 5-petal wildflower blossom silhouette + golden pollen stamen center
  float flMask = 0.0;
  vec3 a = vColor;
  if (vFlower > 0.01 && vBladeUv.y > 0.64) {
    vec2 fp = vec2(vBladeUv.x * 1.12, (vBladeUv.y - 0.81) / 0.19);
    float r = length(fp);
    float ang = atan(fp.y, fp.x) + vFlower * 6.2831;
    float petalR = 0.62 + 0.34 * cos(ang * 5.0);
    bool isStem = (vBladeUv.y < 0.75) && (abs(vBladeUv.x) < 0.24);
    if (!isStem && r > petalR) discard;
    if (!isStem) {
      flMask = 1.0;
      vec3 pollen = (vFlower < 0.42) ? vec3(0.86, 0.48, 0.04) : vec3(0.95, 0.76, 0.12);
      a = mix(a, pollen, 1.0 - smoothstep(0.18, 0.34, r));
    } else {
      a = vec3(0.16, 0.28, 0.065);
    }
  }

  vec3 N = normalize(vNormal);
  if (dot(N, V) < 0.0 && dist < 38.0) N = -N;

  float sunH = dot(up, sunDir);
  // Beer-Lambert canopy self-shading + Kuusk 1985 opposition hotspot
  float above = 1.25 * (1.0 - clamp(vHeight, 0.0, 1.0)) * (1.0 + clamp(vBend * 0.40, 0.0, 0.35));
  float hotspot = 1.0 - exp(-acos(clamp(dot(sunDir, V), -1.0, 1.0)) / 0.12);
  float sunGap = mix(exp(-0.22 * above / max(sunH, 0.14) * hotspot), 1.0, flMask * 0.80);
  float skyGap = mix(exp(-0.58 * above), 1.0, flMask * 0.80);

  float sunVis = (dist < 115.0) ? sampleSunShadow(vWorld, up, sunDir) : 1.0;
  vec3 E0 = vSunLit * sunVis;
  vec3 E = E0 * sunGap;

  float ndl = dot(N, sunDir);
  vec3 aT = a * mix(kLeafTransmission, vec3(0.70), flMask);
  float backGlow = pow(max(dot(-sunDir, V), 0.0), 4.0);
  vec3 trans = aT * (max(-ndl, 0.0) * 0.55 + (0.28 + 0.52 * backGlow) * smoothstep(-0.04, 0.16, sunH)) * 0.62;

  vec3 bounce = E0 * max(sunH, 0.0) * (1.0 - sunGap) * 0.45 * (a + aT);
  vec3 amb = vAmbSky * multiBounceAO(skyGap, a);

  vec3 H = normalize(sunDir + V);
  float sheen = (1.0 - smoothstep(10.0, 32.0, dist)) * (1.0 - flMask);
  float spec = pow(max(dot(N, H), 0.0), 26.0) * 0.24 * max(ndl, 0.0) * sheen;

  vec3 col = E * (a * max(ndl, 0.0) + trans) + a * (amb + bounce) + E * spec;
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

/// Depth-only vertex shader for Earth & Moon terrain tiles in Cascaded Shadow Maps (exact CDLOD radial morph match!).
pub fn shadow_terrain_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 5) in vec4 aMorphPos;\n\
         {FRAME_UBO_GLSL}\n\
         uniform mat4 uLightVP;\n\
         uniform vec3 uTileRelCenter;\n\
         uniform vec3 uTileMorph;\n{}",
        r#"
void main() {
  vec3 childWorld = aPos + uTileRelCenter;
  float vDist = distance(uCamPosAlt.xyz, childWorld);
  float radialMorph = 1.0 - smoothstep(uTileMorph.y, uTileMorph.z, vDist);
  float effMorph = min(uTileMorph.x, radialMorph);
  float m = clamp(1.0 - effMorph, 0.0, 1.0);
  gl_Position = uLightVP * vec4(aPos + aMorphPos.xyz * m + uTileRelCenter, 1.0);
}
"#
    )
}

/// Depth-only vertex shader for Batched Instanced 3D City Buildings in Shadow Maps.
pub fn shadow_inst_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 3) in vec4 iPosScaleXZ;\n\
         layout(location = 4) in vec4 iScaleYRotSeedKind;\n\
         {FRAME_UBO_GLSL}\n\
         uniform mat4 uLightVP;\n{}",
        r#"
void main() {
  float maxDist = max(uCamUpPad.w, 1000.0);
  float instDist = distance(uCamPosAlt.xyz, iPosScaleXZ.xyz);
  float distFade = 1.0 - smoothstep(maxDist * 0.68, maxDist, instDist);
  if (distFade <= 0.02) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec3 up = uPlanetUpTime.xyz;
  vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, up));
  vec3 south = cross(east, up);
  float rot = iScaleYRotSeedKind.y;
  float cs = cos(rot), sn = sin(rot);
  vec3 rx = east * cs + south * sn;
  vec3 rz = -east * sn + south * cs;
  float sxz = abs(iPosScaleXZ.w);
  vec3 sp = vec3(aPos.x * sxz, aPos.y * iScaleYRotSeedKind.x, aPos.z * sxz) * distFade;
  vec3 wPos = iPosScaleXZ.xyz + rx * sp.x + up * sp.y + rz * sp.z;
  gl_Position = uLightVP * vec4(wPos, 1.0);
}
"#
    )
}

/// Shadows of trees, with the light that falls between their leaves.
pub fn shadow_tree_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\nlayout(location = 2) in vec3 aUvPart;\nlayout(location = 3) in vec4 iPosScaleXZ;\n\
         layout(location = 4) in vec4 iScaleYRotSeedKind;\nlayout(location = 5) in vec4 aGive;\n\
         {FRAME_UBO_GLSL}\n\
         uniform mat4 uLightVP;\nuniform float uTreeReach;\nuniform vec2 uBand; // nearest and farthest (m)\nuniform vec2 uEnd;\nout vec2 vUv;\nflat out float vLayer;\nflat out float vStay;\nout vec3 vSpot;\nout vec2 vLeaf;\nuniform vec4 uLeafAt[2];\n{TREE_REACH_GLSL}\n{TREE_SWAY_GLSL}\n{}",
        r#"
void main() {
  float maxDist = treeReach(fract(iScaleYRotSeedKind.z * 17.31 + 0.13), uTreeReach);
  float instDist = distance(uCamPosAlt.xyz, iPosScaleXZ.xyz);
  // As in `tree_vs`: a tree goes by fading. Were its shadow to shrink instead, shadows would sprout wherever one flies
  float distFade = 1.0 - smoothstep(maxDist * 0.70, maxDist, instDist);
  distFade *= 1.0 - smoothstep(uEnd.x, uEnd.y, instDist);
  vStay = distFade;
  vSpot = aPos * vec3(9.0, 13.0, 9.0) + iScaleYRotSeedKind.z * 50.0;
  float lodDist = instDist * clamp(12.0 / iScaleYRotSeedKind.x, 1.0, 1.7);
  if (distFade <= 0.02 || lodDist < uBand.x || lodDist >= uBand.y) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec3 up = uPlanetUpTime.xyz;
  vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, up));
  vec3 south = cross(east, up);
  float cs = cos(iScaleYRotSeedKind.y), sn = sin(iScaleYRotSeedKind.y);
  vec3 sp = vec3(aPos.x * iPosScaleXZ.w, aPos.y * iScaleYRotSeedKind.x, aPos.z * iPosScaleXZ.w);
  vec3 wPos = iPosScaleXZ.xyz + (east * cs + south * sn) * sp.x + up * sp.y + (south * cs - east * sn) * sp.z;
  float shape = floor(iScaleYRotSeedKind.w + 0.02);
  if (uBand.x <= 0.0) wPos += treeSway(iPosScaleXZ.xyz + uOriginModMobile.xyz, up, clamp(aPos.y, 0.0, 1.0), iScaleYRotSeedKind.x, iScaleYRotSeedKind.z, shape, aGive, uPlanetUpTime.w);
  vUv = aUvPart.xy;
  vLeaf = vec2(dot(wPos, uLeafAt[0].xyz) + uLeafAt[0].w, dot(wPos, uLeafAt[1].xyz) + uLeafAt[1].w) * 2.0 - 1.0;
  vLayer = aUvPart.z > 0.15 ? TREE_LOOK[int(shape)] + 8.0 * step(0.5, aGive.w) : -1.0;
  gl_Position = uLightVP * vec4(wPos, 1.0);
}
"#
    )
}

pub fn shadow_tree_fs() -> String {
    "#version 300 es\nprecision highp float;\nuniform highp sampler2DArray uLeaves;\nuniform float uSolid;\nin vec2 vUv;\nflat in float vLayer;\nflat in float vStay;\nin vec3 vSpot;\nin vec2 vLeaf;\n\
     void main() {\n  // Holes that stay where they are on the tree\n  if (vStay < 1.0 && fract(sin(dot(floor(vSpot), vec3(12.9898, 78.233, 37.719))) * 43758.5453) >= vStay) discard;\n  // Where the fine map of leaves takes over\n  float e = max(abs(vLeaf.x), abs(vLeaf.y));\n  if (e < 0.98 && smoothstep(0.80, 0.98, e) <= fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))))) discard;\n  float a = textureLod(uLeaves, vec3(vUv, max(vLayer, 0.0)), 1.5).a;\n  if (uSolid < 0.5 && vLayer >= 0.0 && a < 0.45) discard;\n}\n".to_string()
}

/// Depth-only vertex shader for street furniture.
pub fn shadow_item_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nlayout(location = 0) in vec3 aPos;\nlayout(location = 3) in vec4 iPosSize;\nlayout(location = 4) in vec4 iFwdCode;\n{FRAME_UBO_GLSL}\nuniform mat4 uLightVP;\n{}",
        r#"
void main() {
  vec3 up = uPlanetUpTime.xyz;
  vec3 right = normalize(cross(iFwdCode.xyz, up));
  gl_Position = uLightVP * vec4(iPosSize.xyz + (right * aPos.x + up * aPos.y) * iPosSize.w + iFwdCode.xyz * aPos.z, 1.0);
}
"#
    )
}

pub fn shadow_fs() -> String {
    "#version 300 es\nprecision highp float;\nvoid main() {}\n".to_string()
}

/// Depth-only vertex shader for Instanced Voxel Actors (Player Buggy, Player Airplane, Cars, Trains, Pedestrians)
/// in Cascaded Shadow Maps — matches `actor_vs` morph & walking animation 1:1!
pub fn shadow_actor_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 2) in vec4 aColFlag;\n\
         layout(location = 3) in vec4 iPosScale;\n\
         layout(location = 4) in vec4 iFwdPhase;\n\
         layout(location = 5) in vec4 iUpPad;\n\
         layout(location = 6) in vec4 iTintPad;\n\
         {FRAME_UBO_GLSL}\n\
         uniform mat4 uLightVP;\n{PERSON_GLSL}\n{CRAFT_GLSL}\n{}",
        r#"
void main() {
  if (aColFlag.a < -19.5 && !personPart(aColFlag.g, iUpPad.w) || !carPart(aColFlag.a, iTintPad.rgb, iUpPad.w, aPos.z)) {
    gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    return;
  }
  vec3 fwd = normalize(iFwdPhase.xyz);
  vec3 up0 = normalize(iUpPad.xyz);
  vec3 right = normalize(cross(fwd, up0));
  vec3 trueUp = normalize(cross(right, fwd));

  vec3 lp = aPos;
  float flag = aColFlag.a;
  vec3 ln = vec3(0.0);
  if (flag < -19.5) {
    lp = personPose(lp, ln, flag, iUpPad.w, iTintPad.w, iFwdPhase.w, uPlanetUpTime.w);
  } else if (flag > 29.5) {
    roadWheel(lp, ln, flag, iTintPad.w);
  } else if (flag < -12.5) {
    craftPart(lp, ln, flag, iTintPad.w);
  } else if (flag < -10.5) {
    float doorOpen = clamp(iTintPad.w, 0.0, 1.0);
    float slideDir = (flag < -11.5) ? 1.0 : -1.0;
    lp.z += slideDir * doorOpen * 0.68;
  } else if (flag < -9.5) {
    float doorOpen = clamp(iTintPad.w, 0.0, 1.0);
    vec3 hinge = vec3(0.90, 0.72, 0.62);
    vec3 rel = lp - hinge;
    float ang = doorOpen * 1.18;
    float ca = cos(ang), sa = sin(ang);
    rel = vec3(rel.x * ca - rel.z * sa, rel.y, rel.x * sa + rel.z * ca);
    lp = hinge + rel;
  } else if (flag < -7.5) {
    float side = (flag < -8.5) ? 1.0 : -1.0;
    vec3 pivot = vec3(side * 0.16, 0.10, 0.05);
    vec3 rel = lp - pivot;
    float flap = sin(iFwdPhase.w) * 0.64 * side;
    float cf = cos(flap), sf = sin(flap);
    rel = vec3(rel.x * cf - rel.y * sf, rel.x * sf + rel.y * cf, rel.z);
    lp = pivot + rel;
  } else if (flag < -3.5) {
    vec3 hub = wheelHub(flag);
    vec3 rel = lp - hub;
    float wheelPack = iTintPad.w;
    float spinAng = fract(wheelPack) * 6.2831853;
    float cs = cos(spinAng), sn = sin(spinAng);
    rel = vec3(rel.x, rel.y * cs - rel.z * sn, rel.y * sn + rel.z * cs);
    if (wheelTurn(flag) != 0.0) {
      float steerNorm = mod(floor(wheelPack), 4096.0) / 4095.0;
      float steerAng = (steerNorm * 2.0 - 1.0) * 0.70 * wheelTurn(flag);
      float cy = cos(steerAng), sy = sin(steerAng);
      rel = vec3(rel.x * cy + rel.z * sy, rel.y, -rel.x * sy + rel.z * cy);
    }
    lp = hub + rel;
  }

  float morph = flag < -19.5 || iUpPad.w < -7.5 ? 0.0 : iUpPad.w;
  if (morph > 9.5) {
    craftFold(lp, vec3(0.0), morph);
  } else if (morph > 0.001) {
    float m = clamp(morph, 0.0, 1.0);
    float wOpen = smoothstep(0.14, 0.94, m);
    float tOpen = smoothstep(0.22, 0.98, m);
    float fOpen = smoothstep(0.0, 0.72, m);
    if (abs(lp.x) > 0.82 && lp.z > -3.5) {
      float sx = sign(lp.x);
      float spanOut = abs(lp.x) - 0.80;
      lp.x = sx * (0.76 + spanOut * wOpen);
      lp.z -= (1.0 - wOpen) * spanOut * 0.28;
      lp.y -= (1.0 - wOpen) * 0.14;
    } else if (lp.z < -3.5) {
      lp.x *= mix(0.22, 1.0, tOpen);
      if (lp.y > 0.45) {
        lp.y = mix(0.32, lp.y, tOpen);
      }
    }
    lp.z *= mix(0.42, 1.0, fOpen);
    lp.xy *= mix(0.68, 1.0, fOpen);
  } else if (morph < -0.001) {
    float m = clamp(-morph, 0.0, 1.0);
    float wRetract = smoothstep(0.0, 0.62, m);
    float sRetract = smoothstep(0.05, 0.55, m);
    float cShrink = smoothstep(0.24, 1.0, m);
    if (lp.y < 0.78 && abs(lp.x) > 0.78) {
      lp.x *= mix(1.0, 0.42, wRetract);
      lp.y += wRetract * 0.50;
    } else if (lp.z < -1.75 && lp.y > 0.96) {
      lp.y = mix(lp.y, 0.96, sRetract);
    }
    lp.xy = vec2(lp.x * mix(1.0, 0.44, cShrink), 0.78 + (lp.y - 0.78) * mix(1.0, 0.46, cShrink));
    lp.z *= mix(1.0, 0.62, cShrink);
  }

  float sc = iPosScale.w;
  vec3 wPos = iPosScale.xyz + (right * lp.x + trueUp * lp.y + fwd * lp.z) * sc;
  gl_Position = uLightVP * vec4(wPos, 1.0);
}
"#
    )
}

/// FSR2-Inspired Temporal Anti-Aliasing (TAA) Resolve Pass:
/// - Exact floating-origin-safe depth reprojection (`uPrevViewProj * (wPos + uDeltaOrigin)`)
/// - 3x3 YCoCg variance neighborhood clamping (eliminates ghosting on moving waves, clouds & turns!)
pub fn taa_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uCurrTex;\n\
         uniform sampler2D uHistTex;\n\
         uniform sampler2D uDepthTex;\n\
         uniform mat4 uPrevViewProj;\n\
         uniform vec3 uDeltaOrigin;\n\
         uniform vec2 uJitterUv;\n\
         uniform vec4 uTaaParams; // x = reset(0/1), y = baseAlpha, z = mobile, w = 1 where Gaussian splats are drawn\n\
         #ifdef SPLATS\nuniform highp sampler2D uSplatNear;\n#endif\n\
         in vec2 vUv;\nout vec4 fragColor;\n{}",
        r#"
vec3 rgbToYcocg(vec3 c) {
  float y  =  0.25 * c.r + 0.50 * c.g + 0.25 * c.b;
  float co =  0.50 * c.r - 0.50 * c.b;
  float cg = -0.25 * c.r + 0.50 * c.g - 0.25 * c.b;
  return vec3(y, co, cg);
}

vec3 ycocgToRgb(vec3 c) {
  float t = c.x - c.z;
  return clamp(vec3(t + c.y, c.x + c.z, t - c.y), 0.0, 1.0);
}

float readSceneDistM(vec2 uv, vec3 rd, out bool isSky) {
  float d = textureLod(uDepthTex, uv, 0.0).r;
  bool revZ = uProjParams.z > 0.5;
  isSky = revZ ? (d <= 1e-12) : (d >= 1.0 - 1e-6);
  if (isSky) return 1e9;
  float n = uProjParams.x;
  float f = uProjParams.y;
  float vz = revZ ? (n * f) / max(n + d * (f - n), 1e-7) : (n * f) / max(f - d * (f - n), 1e-7);
  return vz / max(dot(rd, uCamFwdFov.xyz), 1e-4);
}

void main() {
  vec2 texel = 1.0 / max(vec2(textureSize(uCurrTex, 0)), vec2(1.0));
  // Unjittered sample of current frame
  vec2 currUv = clamp(vUv, vec2(0.0), vec2(1.0));
  vec3 curr = texture(uCurrTex, currUv).rgb;
  if (uTaaParams.x > 0.5) {
    fragColor = vec4(curr, 1.0);
    return;
  }

  // Reconstruct camera ray for unjittered pixel center
  vec2 ndc = (vUv - uJitterUv) * 2.0 - 1.0;
  vec3 rd = normalize(
    uCamFwdFov.xyz
    + uCamRightAspect.xyz * (ndc.x * uCamFwdFov.w * uCamRightAspect.w)
    + uCamUpPad.xyz * (ndc.y * uCamFwdFov.w)
  );

  bool isSky;
  float distM = readSceneDistM(vUv, rd, isSky);
  // Nearness of the nearest Gaussian around: at their soft edges the pixel moves with them, not with what is behind
  float lots = 0.0;
#ifdef SPLATS
  if (uTaaParams.w > 0.5) {
    ivec2 top = textureSize(uSplatNear, 0) - 1;
    for (int k = 0; k < 9; k++) {
      float n = texelFetch(uSplatNear, clamp(ivec2(gl_FragCoord.xy) + ivec2(k % 3, k / 3) - 1, ivec2(0), top), 0).r;
      // Things are below zero; of these, thin sea plants are Gaussians and have the last bit set
      if (n < 0.0 && (floatBitsToUint(n) & 1u) == 1u) n = -n;
      lots = max(lots, n);
    }
    float d = 1.0 / (max(lots, 1e-9) * max(dot(rd, uCamFwdFov.xyz), 1e-4));
    if (lots > 0.0 && d < distM) { distM = d; isSky = false; }
  }
#endif
  vec3 prevPos = isSky
    ? (uCamPosAlt.xyz + rd * 50000.0 + uDeltaOrigin)
    : (uCamPosAlt.xyz + rd * distM + uDeltaOrigin);
  vec4 prevClip = uPrevViewProj * vec4(prevPos, 1.0);
  vec2 prevUv = (prevClip.xy / max(prevClip.w, 1e-5)) * 0.5 + 0.5;

  if (prevClip.w <= 0.0 || any(lessThan(prevUv, -texel)) || any(greaterThan(prevUv, 1.0 + texel))) {
    fragColor = vec4(curr, 1.0);
    return;
  }

  // 3x3 YCoCg variance neighborhood clamping (kills ghosting on waves, clouds & fast camera turns!)
  vec3 m1 = vec3(0.0);
  vec3 m2 = vec3(0.0);
  vec3 cMin = vec3(1e9);
  vec3 cMax = vec3(-1e9);
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec3 s = rgbToYcocg(texture(uCurrTex, clamp(vUv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0))).rgb);
      m1 += s;
      m2 += s * s;
      cMin = min(cMin, s);
      cMax = max(cMax, s);
    }
  }
  m1 /= 9.0;
  vec3 sigma = sqrt(max(m2 / 9.0 - m1 * m1, vec3(0.0)));
  float velPx = length((prevUv - vUv) / texel);
  // At rest, widen YCoCg box slightly & blend all 8 Halton subpixel phases for razor-smooth lunar horizon silhouettes!
  float motionT = smoothstep(0.15, 3.5, velPx);
  float sigmaK = mix(1.48, 1.05, motionT);
  vec3 boxMin = max(cMin, m1 - sigma * sigmaK);
  vec3 boxMax = min(cMax, m1 + sigma * sigmaK);
  // Gaussians draw lots for their pixels: one frame says little, so more of the frames before must count, or edges stay ragged
  if (lots > 0.0) {
    float wide = mix(1.9, 1.25, motionT);
    boxMin = max(cMin, m1 - sigma * wide);
    boxMax = min(cMax, m1 + sigma * wide);
  }

  vec3 histY = rgbToYcocg(texture(uHistTex, prevUv).rgb);
  vec3 histClamped = ycocgToRgb(clamp(histY, boxMin, boxMax));

  // Velocity-adaptive blend factor (8-sample SSAA convergence at rest, crisp & responsive during fast motion)
  float baseA = mix(min(uTaaParams.y, 0.085), uTaaParams.y, motionT);
  float alpha = clamp(baseA + smoothstep(0.5, 14.0, velPx) * 0.28 + (isSky ? 0.10 * motionT : 0.0), 0.08, 0.55);
  vec3 resolved = mix(histClamped, curr, alpha);
  fragColor = vec4(resolved, 1.0);
}
"#
    )
}

/// AMD FSR RCAS-Inspired Contrast-Adaptive Sharpening Present Pass (zero haloing!).
pub fn present_sharpen_fs() -> String {
    r#"#version 300 es
precision highp float;
uniform sampler2D uResolvedTex;
uniform float uSharpness;
in vec2 vUv;
out vec4 fragColor;

void main() {
  vec2 texel = 1.0 / max(vec2(textureSize(uResolvedTex, 0)), vec2(1.0));
  vec3 e = texture(uResolvedTex, vUv).rgb;
  if (uSharpness <= 0.001) {
    fragColor = vec4(e, 1.0);
    return;
  }
  vec3 b = texture(uResolvedTex, vUv + vec2(0.0, -texel.y)).rgb;
  vec3 d = texture(uResolvedTex, vUv + vec2(-texel.x, 0.0)).rgb;
  vec3 f = texture(uResolvedTex, vUv + vec2( texel.x, 0.0)).rgb;
  vec3 h = texture(uResolvedTex, vUv + vec2(0.0,  texel.y)).rgb;

  vec3 mn = min(e, min(min(b, d), min(f, h)));
  vec3 mx = max(e, max(max(b, d), max(f, h)));
  // Compute contrast-adaptive negative lobe weight (prevents ringing/haloing on high-contrast silhouettes!)
  vec3 amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-4)), 0.0, 1.0);
  float w = -dot(sqrt(amp), vec3(0.3333)) * (0.18 * uSharpness);
  vec3 col = clamp((e + (b + d + f + h) * w) / (1.0 + 4.0 * w), 0.0, 1.0);
  fragColor = vec4(col, 1.0);
}
"#
    .to_string()
}
