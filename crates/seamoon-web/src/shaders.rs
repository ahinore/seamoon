//! Clean GLSL ES 3.00 (#version 300 es) shaders for Seamoon's Raw WebGL2 engine.
//! Shared FrameUBO (std140, 52 floats = 208 bytes) eliminates per-mesh uniform uploads!

pub const FULLSCREEN_TRI_VS: &str = r#"#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
"#;

const FRAME_UBO_GLSL: &str = r#"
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
};
"#;

/// 3-Cascade World-Anchored Sun Shadow Map Sampling (Hardware PCF + Grazing Lift + Smooth Cascade Fade).
const SHADOW_COMMON_GLSL: &str = r#"
layout(std140) uniform ShadowUBO {
  mat4 uShadowVP[3];
  vec4 uShadowParams; // x = enabled, y = invMapSize, z = r0, w = r2
  vec4 uShadowRadii;  // x = r0, y = r1, z = r2, w = strength
};
uniform highp sampler2DArrayShadow uShadowMap;

float sIgn(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float sampleCascadePcf(int layer, vec3 wPos, vec3 N, vec3 sunDir, float radius) {
  float ndl = max(dot(N, sunDir), 0.0);
  float graze = sqrt(max(0.0, 1.0 - ndl * ndl));
  float texelM = (2.0 * radius) * uShadowParams.y;
  // Normal + sun-direction lift (prevents self-shadowing acne on steep slopes & grazing sun)
  vec3 lifted = wPos + N * (texelM * (1.25 + 1.85 * graze)) + sunDir * (texelM * 0.70);
  vec3 sc = (uShadowVP[layer] * vec4(lifted, 1.0)).xyz;
  if (sc.z <= 0.0 || sc.z >= 0.999) return 1.0;

  float ang = sIgn(gl_FragCoord.xy) * 6.2831853;
  float ca = cos(ang), sa = sin(ang);
  mat2 rot = mat2(ca, -sa, sa, ca);
  float spread = uShadowParams.y * 1.15;

  float s = 0.0;
  s += texture(uShadowMap, vec4(sc.xy + rot * vec2(-0.62, -0.35) * spread, float(layer), sc.z));
  s += texture(uShadowMap, vec4(sc.xy + rot * vec2( 0.65, -0.28) * spread, float(layer), sc.z));
  s += texture(uShadowMap, vec4(sc.xy + rot * vec2(-0.32,  0.64) * spread, float(layer), sc.z));
  s += texture(uShadowMap, vec4(sc.xy + rot * vec2( 0.36,  0.61) * spread, float(layer), sc.z));
  return s * 0.25;
}

float sampleSunShadow(vec3 wPos, vec3 N, vec3 sunDir) {
  if (uShadowParams.x < 0.5 || uShadowRadii.w <= 0.001) return 1.0;
  vec3 sc0 = (uShadowVP[0] * vec4(wPos, 1.0)).xyz;
  vec2 e0 = abs(sc0.xy - 0.5) * 2.0;
  float m0 = max(e0.x, e0.y);
  if (m0 < 0.97 && sc0.z > 0.0 && sc0.z < 1.0) {
    float s0 = sampleCascadePcf(0, wPos, N, sunDir, uShadowRadii.x);
    if (m0 > 0.80) {
      float s1 = sampleCascadePcf(1, wPos, N, sunDir, uShadowRadii.y);
      s0 = mix(s0, s1, smoothstep(0.80, 0.97, m0));
    }
    return mix(1.0, s0, uShadowRadii.w);
  }
  vec3 sc1 = (uShadowVP[1] * vec4(wPos, 1.0)).xyz;
  vec2 e1 = abs(sc1.xy - 0.5) * 2.0;
  float m1 = max(e1.x, e1.y);
  bool hasC2 = uShadowRadii.z > 1.0;
  if (m1 < 0.97 && sc1.z > 0.0 && sc1.z < 1.0) {
    float s1 = sampleCascadePcf(1, wPos, N, sunDir, uShadowRadii.y);
    if (hasC2) {
      if (m1 > 0.80) {
        float s2 = sampleCascadePcf(2, wPos, N, sunDir, uShadowRadii.z);
        s1 = mix(s1, s2, smoothstep(0.80, 0.97, m1));
      }
      return mix(1.0, s1, uShadowRadii.w);
    } else {
      float edgeFade = 1.0 - smoothstep(0.80, 0.97, m1);
      return mix(1.0, s1, uShadowRadii.w * edgeFade);
    }
  }
  if (!hasC2) return 1.0;
  vec3 sc2 = (uShadowVP[2] * vec4(wPos, 1.0)).xyz;
  vec2 e2 = abs(sc2.xy - 0.5) * 2.0;
  float m2 = max(e2.x, e2.y);
  if (m2 < 0.98 && sc2.z > 0.0 && sc2.z < 1.0) {
    float s2 = sampleCascadePcf(2, wPos, N, sunDir, uShadowRadii.z);
    float edgeFade = 1.0 - smoothstep(0.80, 0.98, m2);
    return mix(1.0, s2, uShadowRadii.w * edgeFade);
  }
  return 1.0;
}
"#;

/// Dynamic Nighttime 3D City Lights UBO (binding = 2, up to 16 nearest streetlamps & commercial neon signs).
/// Zero cost during daytime (`uCityLightMeta.x < 0.5`).
const CITY_LIGHT_COMMON_GLSL: &str = r#"
layout(std140) uniform CityLightUBO {
  vec4 uCityLightPosRad[16]; // xyz = origin-relative world pos, w = influence radius (m)
  vec4 uCityLightCol[16];    // rgb = linear HDR color, w = intensity * nightStrength * edgeFade
  vec4 uCityLightMeta;       // x = active count (0..16), y = nightStrength (0..1)
};

vec3 evalCityLights(vec3 wPos, vec3 N, vec3 V, float rough, vec3 albedo) {
  int cnt = int(uCityLightMeta.x + 0.5);
  if (cnt <= 0) return vec3(0.0);
  vec3 sum = vec3(0.0);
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

const ATMO_COMMON_GLSL: &str = r#"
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
  return texture(tLut, atmoTransmittanceUv(rKm, mu)).rgb;
}

vec3 sampleMultiScatter(sampler2D msLut, float rKm, float muSun) {
  vec2 uv = vec2(clamp(muSun * 0.5 + 0.5, 0.0, 1.0), clamp((rKm - ATMO_RE) / (ATMO_RA - ATMO_RE), 0.0, 1.0));
  return texture(msLut, uv).rgb;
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

const PERIODIC_NOISE_GLSL: &str = r#"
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

float evalOrbitalCloudCover(vec3 up, float timeSec) {
  float a = timeSec * 0.00018;
  float ca = cos(a), sa = sin(a);
  vec3 p = vec3(up.x * ca - up.z * sa, up.y, up.x * sa + up.z * ca);
  float lat = abs(p.y);
  float latBelt = 0.72 + 0.40 * exp(-pow((lat - 0.56) / 0.24, 2.0))
                + 0.36 * exp(-pow(lat / 0.14, 2.0))
                - 0.28 * exp(-pow((lat - 0.30) / 0.11, 2.0));
  vec3 w = vec3(
    pNoise3Grad(p * 3.8 + vec3(1.7, 3.1, 2.3), 128.0).x - 0.5,
    pNoise3Grad(p * 3.8 + vec3(5.3, 1.9, 7.1), 128.0).x - 0.5,
    pNoise3Grad(p * 3.8 + vec3(8.9, 6.2, 4.4), 128.0).x - 0.5
  );
  vec3 q = p + w * 0.18;
  float n1 = pNoise3Grad(q * 6.5, 128.0).x;
  float n2 = pNoise3Grad(q * 15.0 + vec3(3.2, 7.8, 1.4), 256.0).x;
  float n3 = pNoise3Grad(q * 34.0 + vec3(9.1, 2.5, 6.3), 512.0).x;
  float f = n1 * 0.52 + n2 * 0.31 + n3 * 0.17;
  return smoothstep(0.46, 0.74, f * latBelt);
}
"#;

/// Shared physically-based nature helpers inspired by `lightweightvk_ai`:
/// - PROSPECT/LOPEX leaf transmission spectrum & multi-bounce colored AO (Jimenez 2016)
/// - Ghost-of-Tsushima flowing downwind meadow gust fronts (`evalWindGust`)
/// - Real-time drifting cumulus cloud shadow projection (`evalCloudShadow`) synced 1:1 with `clouds_fs`!
const NATURE_COMMON_GLSL: &str = r#"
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

// Analytical real-time cumulus cloud shadow matching `clouds_fs` coordinates & wind drift!
float evalCloudShadow(vec3 roKm, vec3 up, vec3 sunDir, float timeSec, float cloudsOn, float camAltKm) {
  if (cloudsOn < 0.5 || camAltKm > 48.0) return 1.0;
  float mu = dot(up, sunDir);
  if (mu <= 0.02) return 1.0;
  float hKm = max(length(roKm) - ATMO_RE, 0.0);
  if (hKm > 2.8) return 1.0;
  float tCloud = clamp((2.5 - hKm) / max(mu, 0.14), 0.0, 26.0);
  vec3 pKm = roKm + sunDir * tCloud;
  vec3 wind = vec3(timeSec * 0.012, 0.0, timeSec * 0.007);
  vec3 q = pKm * 0.24 + wind;
  float c0 = pNoise3Grad(q, 128.0).x;
  float c1 = pNoise3Grad(q * 2.4 + vec3(3.1, 7.2, 1.9), 256.0).x;
  float cov = smoothstep(0.51, 0.76, c0 * 0.68 + c1 * 0.32);
  float altFade = (1.0 - smoothstep(26.0, 46.0, camAltKm)) * smoothstep(0.02, 0.14, mu);
  return 1.0 - cov * 0.68 * altFade;
}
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
  return texture(tLut, vec2(clamp((d - (ATMO_RA - r)) / max(rho + H - (ATMO_RA - r), 1e-5), 0.0, 1.0), clamp(rho / max(H, 1e-5), 0.0, 1.0))).rgb;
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
  return texture(tLut, vec2(clamp((d - (ATMO_RA - r)) / max(rho + H - (ATMO_RA - r), 1e-5), 0.0, 1.0), clamp(rho / max(H, 1e-5), 0.0, 1.0))).rgb;
}
vec3 sampleMultiScatter(sampler2D msLut, float rKm, float muSun) {
  return texture(msLut, vec2(clamp(muSun * 0.5 + 0.5, 0.0, 1.0), clamp((rKm - ATMO_RE) / (ATMO_RA - ATMO_RE), 0.0, 1.0))).rgb;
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

pub fn sky_stars_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nin vec2 vUv;\nout vec4 fragColor;\n{FRAME_UBO_GLSL}\n{}",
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
  if (h > 0.992) {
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
         {FRAME_UBO_GLSL}\n\
         uniform vec3 uTileRelCenter;\n\
         uniform float uTileScale;\n\
         uniform vec3 uTileMorph;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vColor;\nout vec4 vBiome;\nout vec4 vFeature;\nout float vPxPerM;\n{}",
        r#"
void main() {
  // Per-vertex CDLOD radial morph + temporal birth slide:
  // m=1 -> exact parent triangle/normal/color/elev at outer tile edge, m=0 -> full child inside radial ring!
  vec3 childWorld = aPos * uTileScale + uTileRelCenter;
  float vDist = distance(uCamPosAlt.xyz, childWorld);
  float radialMorph = 1.0 - smoothstep(uTileMorph.y, uTileMorph.z, vDist);
  float effMorph = min(uTileMorph.x, radialMorph);
  float m = clamp(1.0 - effMorph, 0.0, 1.0);
  vec3 pos = aPos + aMorphPos.xyz * m;
  vec3 wPos = pos * uTileScale + uTileRelCenter;
  vWorld = wPos;
  vNormal = normalize(aNormal + aMorphNorm * m);
  vColor = aColor + aMorphCol * m;
  vBiome = vec4(aBiome.x + aMorphPos.w * m, aBiome.yzw);
  vFeature = aFeature;
  float dist = distance(uCamPosAlt.xyz, wPos);
  vPxPerM = dist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

pub fn earth_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform sampler2D uSkyViewLut;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vColor;\nin vec4 vBiome;\nin vec4 vFeature;\nin float vPxPerM;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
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
  // Per-pixel smooth distance fade for tile-level feature & close-up biome overlays so adjacent
  // orbital LOD levels (e.g. L6 next to L7 at 500 km alt) NEVER show a rectangular block boundary!
  float featDistW = 1.0 - smoothstep(55000.0, 135000.0, dist);
  float riverW  = vFeature.x * featDistW;
  float canyonW = vFeature.y * featDistW;
  float urbanPlanetary = vFeature.z; // Continuous planetary 2D city master map across L0..L16!
  float urbanW  = urbanPlanetary * featDistW;
  float forestW = vFeature.w * featDistW;

  // Precision-safe 4096m-periodic Earth surface coordinates + anisotropic max-axis grazing anti-aliasing!
  vec3 detailP = vWorld + uOriginModMobile.xyz;
  float ndvEarth = max(dot(N0, V), 0.0);
  float pxMin = min(length(dFdx(detailP)), length(dFdy(detailP)));
  float pxMax = max(length(dFdx(detailP)), length(dFdy(detailP)));
  float grazeEarth = 1.0 - smoothstep(0.06, 0.36, ndvEarth);
  float pxM   = max(mix(mix(pxMin * 1.30, pxMax * 0.68, 0.50), pxMax * 1.10, grazeEarth), 1e-4);

  // 6 exact-integer 4096m-periodic octaves: 64m -> 16m -> 4m -> 1.0m -> 0.25m -> 0.0625m (6.25 cm!)
  float w64  = (1.0 - smoothstep(14000.0, 95000.0, dist)) * smoothstep(42.0, 12.0, pxM);
  float w16  = (1.0 - smoothstep(3200.0, 24000.0, dist))  * smoothstep(12.0,  3.0, pxM);
  float w4   = (1.0 - smoothstep(550.0, 4200.0, dist))    * smoothstep(3.2,   0.7, pxM);
  float w1   = (1.0 - smoothstep(120.0, mobile > 0.5 ? 450.0 : 1050.0, dist)) * smoothstep(1.0, 0.22, pxM);
  float w025 = (1.0 - smoothstep(22.0,  mobile > 0.5 ? 110.0 : 240.0, dist))  * smoothstep(0.32, 0.08, pxM);
  float w006 = (1.0 - smoothstep(5.0,   mobile > 0.5 ? 24.0  : 52.0, dist))   * smoothstep(0.085, 0.018, pxM);

  vec4 n64  = (w64  > 0.002) ? pNoise3Grad(detailP * (1.0 / 64.0),   64.0)    : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n16  = (w16  > 0.002) ? pNoise3Grad(detailP * (1.0 / 16.0),   256.0)   : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n4   = (w4   > 0.002) ? pNoise3Grad(detailP * (1.0 / 4.0),    1024.0)  : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n1   = (w1   > 0.002) ? pNoise3Grad(detailP * (1.0 / 1.0),    4096.0)  : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n025 = (w025 > 0.002) ? pNoise3Grad(detailP * (1.0 / 0.25),   16384.0) : vec4(0.5, 0.0, 0.0, 0.0);
  vec4 n006 = (w006 > 0.002) ? pNoise3Grad(detailP * 16.0,           65536.0) : vec4(0.5, 0.0, 0.0, 0.0);
  // Crisp 2cm blade/sand micro-grain right beneath buggy wheels & low hovers
  float w002 = (1.0 - smoothstep(1.5, mobile > 0.5 ? 7.0 : 16.0, dist)) * smoothstep(0.025, 0.006, pxM);
  float g002 = (w002 > 0.002) ? (pNoise3Grad(detailP * 48.0, 196608.0).x - 0.5) * w002 : 0.0;

  vec3 east = normalize(cross(abs(up.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up));
  vec3 north = cross(up, east);
  vec2 surfXY = vec2(dot(detailP, east), dot(detailP, north));

  vec3 albedo = vColor;
  float rough = 0.86;
  float microSparkle = 0.0;
  float normalGain = 1.0;
  float vegW = 0.0;
  float meadowW = 0.0;
  float meadowGust = 0.0;
  float surfAo = 1.0;

  bool isOrbitalOcean = (elev <= 0.0) && (camAltKm > 80.0);
  if (isOrbitalOcean) {
    // Rich NASA Blue Marble orbital ocean color & smooth specular sun-glint (ZERO sea-mesh grid!)
    float depthT = clamp(-elev / 3200.0, 0.0, 1.0);
    albedo = mix(vec3(0.014, 0.115, 0.210), vec3(0.003, 0.022, 0.072), depthT);
    rough = 0.22;
    N = up;
    normalGain = 0.0;
  } else if (elev <= 0.0) {
    // Detailed shallow seabed: rippled coastal sand & rocky reef patches
    float ripple = 0.5 + 0.5 * sin(surfXY.x * 1.9 + surfXY.y * 0.7 + n4.x * 4.5);
    float grit = (n16.x - 0.5) * 0.24 * w16 + (n4.x - 0.5) * 0.20 * w4 + (ripple - 0.5) * 0.14 * w4
               + (n1.x - 0.5) * 0.18 * w1;
    albedo *= clamp(1.0 + grit, 0.58, 1.42);
    normalGain = 0.95;
  } else {
    // ---- Biome-specific procedural surface textures (faded cleanly into morphed vColor at orbital distances!) ----
    float detailBiomeW = 1.0 - smoothstep(70000.0, 175000.0, dist);
    float snowLine = mix(2750.0, 320.0, smoothstep(0.55, 0.92, absLat));
    float snowW = smoothstep(snowLine - 220.0, snowLine + 260.0, elev + (n64.x - 0.5) * 280.0)
                * (1.0 - smoothstep(0.40, 0.68, slope)) * detailBiomeW;
    float beachW = (1.0 - smoothstep(4.0, 18.0, elev + (n16.x - 0.5) * 5.0))
                 * (1.0 - smoothstep(0.14, 0.30, slope)) * (1.0 - urbanW) * detailBiomeW;
    float desertW = (1.0 - smoothstep(-0.22, 0.02, moist)) * (1.0 - snowW) * (1.0 - beachW)
                  * (1.0 - forestW) * (1.0 - urbanW) * detailBiomeW;
    float cliffW = max(canyonW, smoothstep(0.24, 0.56, slope) * detailBiomeW) * (1.0 - urbanW * 0.6);

    // 1. Broad natural land mottling + crisp multi-scale micro-grain
    float macroVar = (n64.x - 0.5) * 0.22 * w64 + (n16.x - 0.5) * 0.18 * w16;
    float microVar = (n4.x - 0.5) * 0.18 * w4 + (n1.x - 0.5) * 0.20 * w1
                   + (n025.x - 0.5) * 0.24 * w025 + (n006.x - 0.5) * 0.34 * w006 + g002 * 0.42;

    // 2. Grasslands / Meadows: multi-scale vegetation patches, wildflowers, shrubs & Ghost-of-Tsushima wind waves!
    float grassMask = (1.0 - snowW) * (1.0 - beachW) * (1.0 - desertW) * (1.0 - cliffW) * (1.0 - urbanW);
    vegW = grassMask * detailBiomeW;
    meadowW = grassMask * (1.0 - forestW) * detailBiomeW;
    surfAo = mix(1.0, 0.56, forestW) * mix(1.0, 0.78, smoothstep(0.24, 0.65, slope));
    if (grassMask > 0.02 && w64 > 0.005) {
      vec3 lushGrass  = vec3(0.098, 0.238, 0.068);
      vec3 dryGrass   = vec3(0.218, 0.272, 0.106);
      vec3 alpineMoss = vec3(0.115, 0.165, 0.064);
      vec3 bladeTip   = vec3(0.245, 0.365, 0.108);
      vec3 soilSpeck  = vec3(0.165, 0.138, 0.092);
      float tuft = smoothstep(0.24, 0.76, n4.x * 0.50 + n1.x * 0.32 + n025.x * 0.18);
      float blade = smoothstep(0.42, 0.78, n006.x + g002 * 0.55);
      // Multi-scale ecological patches (emerald hollows, warm fescue ridges, mossy slopes & wildflower glades)
      float pLarge = (n64.x - 0.5) * 2.0 * w64;
      float pSmall = (n16.x - 0.5) * 2.0 * w16;
      vec3 grassTex = mix(dryGrass, lushGrass, clamp(moist * 0.85 + 0.28 + pSmall * 0.28 + pLarge * 0.26, 0.0, 1.0));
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
      albedo = mix(albedo, grassTex, grassMask * (0.46 * w16 + 0.34 * w4));

      // Distant grass canopy optics: darker bases from above, yellower sunlit tips at grazing angles + flowing wind waves!
      float grazing = 1.0 - clamp(dot(N0, V), 0.0, 1.0);
      meadowGust = (meadowW > 0.02 && w64 > 0.01) ? evalWindGust(surfXY, timeSec) * meadowW * w64 : 0.0;
      float canopyBright = mix(0.84, 1.13, smoothstep(0.28, 0.94, grazing)) * (1.0 + 0.24 * meadowGust);
      albedo *= mix(1.0, canopyBright, meadowW * w64);
      albedo = mix(albedo, albedo * vec3(1.06, 1.04, 0.84) + vec3(0.004, 0.004, 0.0), meadowW * smoothstep(0.48, 0.95, grazing) * w64);
    }

    // 3. Farmland patches with fine plowed crop furrows
    float fieldMask = smoothstep(12.0, 40.0, elev) * (1.0 - smoothstep(260.0, 520.0, elev))
                    * (1.0 - smoothstep(0.06, 0.16, slope)) * (1.0 - forestW) * (1.0 - urbanW) * (1.0 - desertW);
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
      vec3 floorCol = mix(humus, moss, dapple) * clamp(1.0 + microVar * 1.15, 0.58, 1.45);
      albedo = mix(albedo, floorCol, forestW * 0.78);

      // Aerial canopy carpet beyond ~1.4 km: textured dark conifer/broadleaf crown clusters so far impostors
      // dissolve invisibly into forested mountain ranges all the way to the 90 km horizon!
      float canopyDistW = smoothstep(1100.0, 4600.0, dist) * (1.0 - smoothstep(42000.0, 105000.0, dist));
      if (canopyDistW > 0.005) {
        float crownCluster = n16.x * 0.62 + n64.x * 0.38;
        float standPatch = smoothstep(0.24, 0.78, n64.x);
        float crownBump = smoothstep(0.22, 0.82, crownCluster);
        vec3 pineCanopy = vec3(0.032, 0.088, 0.036);
        vec3 leafCanopy = vec3(0.078, 0.158, 0.044);
        vec3 warmCanopy = vec3(0.155, 0.145, 0.048);
        vec3 aerialForest = mix(pineCanopy, leafCanopy, standPatch * 0.68);
        aerialForest = mix(aerialForest, warmCanopy, smoothstep(0.76, 0.94, n16.x) * 0.28);
        // Inter-crown shadow crevices & sunlit crown tops matching 3D/impostor forest contrast
        aerialForest *= (0.56 + 0.68 * crownBump);
        albedo = mix(albedo, aerialForest, forestW * canopyDistW * 0.88);
        normalGain = mix(normalGain, 1.65, forestW * canopyDistW);
      } else {
        normalGain = mix(normalGain, 1.15, forestW);
      }
    }

    // 5. Beaches & wet shoreline: wind sand ripples + glossy wet sand + quartz sparkle
    if (beachW > 0.02) {
      float wetW = 1.0 - smoothstep(0.4, 3.0, elev + (n4.x - 0.5) * 0.9);
      float ripple = 0.5 + 0.5 * sin((surfXY.x * 0.82 + surfXY.y * 0.57) * 2.8 + n4.x * 3.6);
      vec3 drySand = vec3(0.66, 0.59, 0.44) * (1.0 + (ripple - 0.5) * 0.14 * w4 + (n1.x - 0.5) * 0.18 * w1 + (n025.x - 0.5) * 0.16 * w025);
      vec3 wetSand = vec3(0.32, 0.28, 0.20) * (1.0 + (n1.x - 0.5) * 0.12 * w1);
      albedo = mix(albedo, mix(drySand, wetSand, wetW), beachW * 0.85);
      rough = mix(rough, mix(0.84, 0.24, wetW), beachW);
      microSparkle += beachW * (1.0 - wetW) * pow(max(0.0, n025.x - 0.66) / 0.34, 5.5) * w025 * 0.55;
      normalGain = mix(normalGain, 0.72, beachW);
    }

    // 6. Desert / arid plains: wind-blown ripples & rocky ochre scree
    if (desertW > 0.02) {
      float duneRip = 0.5 + 0.5 * sin((surfXY.x * 0.75 - surfXY.y * 0.66) * 1.4 + n16.x * 4.2);
      float pebble = smoothstep(0.66, 0.86, n1.x) * 0.20 - smoothstep(0.34, 0.14, n1.x) * 0.22;
      albedo *= mix(1.0, clamp(1.0 + (duneRip - 0.5) * 0.18 * w4 + pebble * w1 + microVar * 0.8, 0.60, 1.42), desertW);
      normalGain = mix(normalGain, 1.15, desertW);
    }

    // 7. Cliffs, canyons & alpine rock: tilted geological strata + iron-oxide veins + mossy ledges + fractured crevices
    if (cliffW > 0.02) {
      float tiltElev = elev * 0.24 + (surfXY.x * 0.018 - surfXY.y * 0.012);
      float strataA = 0.5 + 0.5 * sin(tiltElev + n64.x * 5.2 + n16.x * 2.6 + n4.x * 0.95);
      float strataB = 0.5 + 0.5 * sin(tiltElev * 2.7 + n16.x * 3.8);
      float strata = strataA * 0.68 + strataB * 0.32;
      float crack = 1.0 - smoothstep(0.02, 0.15, abs(n4.x * 2.0 - 1.0));
      float scree = smoothstep(0.64, 0.86, n1.x) * 0.24 - smoothstep(0.36, 0.14, n1.x) * 0.26;
      vec3 redRock = mix(vec3(0.44, 0.20, 0.12), vec3(0.70, 0.44, 0.26), strata);
      vec3 slateDark = vec3(0.19, 0.22, 0.26);
      vec3 graniteLit = vec3(0.48, 0.49, 0.47);
      vec3 ironOchre = vec3(0.44, 0.28, 0.17);
      vec3 alpineRock = mix(slateDark, graniteLit, strata);
      alpineRock = mix(alpineRock, ironOchre, smoothstep(0.68, 0.90, n64.x * 0.6 + strataB * 0.4) * 0.36);
      vec3 rockCol = mix(alpineRock, redRock, canyonW);
      // Moss & lichen clinging to flatter horizontal rock ledges below snowline
      float ledgeMoss = smoothstep(0.62, 0.86, dot(N0, up)) * (1.0 - snowW) * smoothstep(-0.18, 0.22, moist);
      rockCol = mix(rockCol, vec3(0.13, 0.21, 0.085), ledgeMoss * 0.48 * w16);
      rockCol *= clamp(1.0 - crack * 0.40 * w4 + scree * w1 + (n025.x - 0.5) * 0.26 * w025, 0.42, 1.50);
      albedo = mix(albedo, rockCol, cliffW * 0.90);
      rough = mix(rough, 0.92, cliffW);
      normalGain = mix(normalGain, 1.75, cliffW);
    }

    // 8. Alpine snow & polar ice: wind-carved sastrugi + sunlit ice crystal micro-sparkle
    if (snowW > 0.02) {
      float drift = 0.5 + 0.5 * sin((surfXY.x * 0.62 + surfXY.y * 0.78) * 0.95 + n16.x * 3.8);
      vec3 snowCol = mix(vec3(0.74, 0.81, 0.90), vec3(0.95, 0.97, 1.0), 0.55 + 0.45 * drift);
      snowCol *= clamp(1.0 + (n4.x - 0.5) * 0.12 * w4 + (n1.x - 0.5) * 0.10 * w1, 0.82, 1.12);
      albedo = mix(albedo, snowCol, snowW * 0.88);
      rough = mix(rough, 0.48, snowW);
      microSparkle += snowW * pow(max(0.0, n025.x - 0.62) / 0.38, 6.0) * w025 * 1.15;
      normalGain = mix(normalGain, 0.78, snowW);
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
      albedo = mix(albedo, nearUCol, urbanW * 0.82);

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
        float mapAlpha = clamp(smoothstep(0.06, 0.34, urbanPlanetary) * aerialCityW * 0.90, 0.0, 0.92);
        albedo = mix(albedo, mapCol, mapAlpha);
      }
      rough = mix(rough, 0.82, urbanPlanetary * 0.85);
      normalGain = mix(normalGain, 0.62, urbanW);
    }

    // Global multi-scale albedo crispness for remaining blended terrain
    albedo *= clamp(1.0 + macroVar * 0.55 + microVar * 0.50, 0.62, 1.42);

    // 10. Organic riverbanks (noise-perturbed shoreline!) + physical Fresnel/glitter water matching sea_fs!
    float rEdge = riverW + (n16.x - 0.5) * 0.14 * w16 + (n4.x - 0.5) * 0.14 * w4 + (n1.x - 0.5) * 0.08 * w1;
    if (rEdge > 0.16) {
      float bankW = smoothstep(0.16, 0.36, rEdge) * (1.0 - smoothstep(0.36, 0.58, rEdge));
      vec3 wetBank = mix(vec3(0.24, 0.21, 0.15), vec3(0.12, 0.11, 0.08), smoothstep(2.0, 16.0, elev));
      albedo = mix(albedo, wetBank * (1.0 + (n1.x - 0.5) * 0.28 * w1), bankW * 0.78);
      rough = mix(rough, 0.34, bankW);
    }
  }

  // Apply 6-octave tangent-plane micro-normal relief (crisp rock crags, grass blades, sand & gravel!)
  float riverMask = (elev > 0.0)
    ? smoothstep(0.34, 0.56, riverW + (n16.x - 0.5) * 0.14 * w16 + (n4.x - 0.5) * 0.14 * w4 + (n1.x - 0.5) * 0.08 * w1)
    : 0.0;
  normalGain *= (1.0 - riverMask);
  if (w64 > 0.002 && normalGain > 0.01) {
    vec3 g = n64.yzw  * (0.26 * w64)
           + n16.yzw  * (0.34 * w16)
           + n4.yzw   * (0.38 * w4)
           + n1.yzw   * (0.36 * w1)
           + n025.yzw * (0.34 * w025)
           + n006.yzw * (0.44 * w006);
    g *= normalGain;
    g -= N0 * dot(g, N0);
    float gLen = length(g);
    if (gLen > 0.88) g *= (0.88 / gLen);
    N = normalize(N - g);
  }

  float sunH = dot(up, sunDir);
  float planetLit = (atmoRaySphere(roKm, sunDir, ATMO_RE - 0.08).x > 0.0) ? 0.0 : 1.0;
  vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
  vec3 sunIrrad = sunTrans * sunInt * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * sunInt;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);

  float ndl = max(dot(N, sunDir), 0.0);
  float cloudVis = isOrbitalOcean ? 1.0 : evalCloudShadow(roKm, up, sunDir, timeSec, uFlags.y, camAltKm);
  float sunVis = ((ndl > 0.001 && !isOrbitalOcean) ? sampleSunShadow(vWorld, N0, sunDir) : 1.0) * cloudVis;
  // Softened upright-blade diffuse wrap & backlit PROSPECT leaf transmission on meadows & forest canopy!
  float effVeg = vegW * (1.0 - riverMask);
  float diffLit = mix(ndl, clamp((dot(N, sunDir) + 0.14) / 1.14, 0.0, 1.0), effVeg);
  float vegTrans = effVeg * (0.24 - 0.24 * dot(sunDir, V)) * (0.45 + 0.35 * pow(max(dot(-sunDir, V), 0.0), 4.0))
                 * smoothstep(-0.06, 0.18, sunH);

  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), mix(96.0, 14.0, rough)) * mix(0.48, 0.04, rough) * ndl * sunVis;
  // Wind-gust glossy sheen rolling across sun-kissed meadows
  spec += meadowGust * pow(max(dot(N, H), 0.0), 18.0) * 0.13 * ndl * sunVis;
  if (microSparkle > 0.001) {
    float spLobe = pow(max(dot(reflect(-sunDir, N), V), 0.0), 12.0);
    spec += microSparkle * spLobe * ndl * sunVis * 0.85;
  }

  vec3 ambSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.07 + 0.93 * dayAmt) * multiBounceAO(surfAo, albedo);
  vec3 directLit = sunIrrad * sunVis * (albedo * diffLit + albedo * kLeafTransmission * (vegTrans * 0.55));
  vec3 col = directLit + albedo * ambSky + sunIrrad * spec;
  if (elev > 0.0 && camAltKm < 3.5) {
    col += evalCityLights(vWorld, N, V, rough, albedo);
  }

  // Seamless physical river water optics matching `sea_fs` (Fresnel uSkyViewLut reflection + GGX glitter + estuary teal blend!)
  if (riverMask > 0.005) {
    vec3 wrG = vec3(0.0);
    if (w16 > 0.005) {
      vec4 wA = pNoise3Grad(detailP * (1.0 / 16.0) + east * (timeSec * 0.14), 256.0);
      wrG += wA.yzw * (0.14 * w16);
    }
    if (w4 > 0.005) {
      vec4 wB = pNoise3Grad(detailP * (1.0 / 4.0) - north * (timeSec * 0.24), 1024.0);
      wrG += wB.yzw * (0.16 * w4);
    }
    wrG -= up * dot(wrG, up);
    vec3 rN = normalize(up - wrG * 0.55);
    float rNdl = max(dot(up, sunDir), 0.0);
    float rVis = (rNdl > 0.001) ? sampleSunShadow(vWorld, up, sunDir) : 1.0;
    // Match sea_fs shallow-estuary teal near sea level -> rich deep freshwater upstream
    float estuaryBlend = 1.0 - smoothstep(0.0, 18.0, elev);
    vec3 riverBody = mix(vec3(0.011, 0.072, 0.115), vec3(0.016, 0.118, 0.162), estuaryBlend);
    vec3 rWater = riverBody * (sunIrrad * rNdl * rVis + max(skyMs * 0.50, vec3(0.002, 0.004, 0.009)) * (0.06 + 0.94 * dayAmt));

    float rNdv = max(dot(rN, V), 0.001);
    float rFresnel = 0.02 + 0.98 * pow(1.0 - rNdv, 5.0);
    vec3 rRefl = reflect(-V, rN);
    if (dot(rRefl, up) < 0.02) rRefl = normalize(rRefl + up * (0.02 - dot(rRefl, up)));
    vec3 rEnv = (camAltKm < 90.0) ? texture(uSkyViewLut, skyDirToUv(rRefl, camUp, sunDir)).rgb : skyMs * 0.42;

    float rRough = 0.14;
    vec3 rH = normalize(sunDir + V);
    float rNdh = max(dot(rN, rH), 0.0);
    float ra2 = rRough * rRough * rRough * rRough;
    float rDen = rNdh * rNdh * (ra2 - 1.0) + 1.0;
    float rD = ra2 / max(ATMO_PI * rDen * rDen, 1e-5);
    vec3 rGlint = sunIrrad * rD * rFresnel * rNdl * rVis * 0.24;

    vec3 riverCol = mix(rWater, rEnv, rFresnel * 0.86) + rGlint;
    col = mix(col, riverCol, riverMask);
  }

  if (elev < -0.5 && uFlags.z > 0.01 && camAltKm < 0.5) {
    float caust = pow(max(0.0, sin(detailP.x * 0.45 + timeSec * 1.9) * cos(detailP.z * 0.42 - timeSec * 1.5)), 2.0);
    col += vec3(0.18, 0.48, 0.52) * caust * exp(elev / 22.0) * dayAmt * 0.65;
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
      float altGain = mix(0.62, 2.05, smoothstep(2.0, 65.0, camAltKm));
      col += lightCol * pattern * nightMask * farCityLightW * altGain;
    }
  }

  float spaceCloudW = smoothstep(45.0, 260.0, camAltKm) * uFlags.y;
  if (spaceCloudW > 0.01) {
    float cov = evalOrbitalCloudCover(up, timeSec);
    float cloudLit = smoothstep(-0.08, 0.18, sunH) * max(dot(up, sunDir), 0.0);
    vec3 cloudCol = vec3(0.95, 0.97, 1.0) * (sunIrrad * cloudLit * 1.1 + skyMs * 0.35 * dayAmt);
    // Thin cloud tops above glowing night metropolises catch a subtle warm city underglow!
    float nightC = smoothstep(0.06, -0.10, sunH);
    cloudCol += vec3(1.00, 0.68, 0.28) * urbanPlanetary * nightC * (0.42 * (1.0 - cov * 0.5));
    col = mix(col, cloudCol, cov * spaceCloudW * 0.82);
  }

  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

pub fn sea_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in float aDepth;\n\
         {FRAME_UBO_GLSL}\n\
         uniform vec3 uTileRelCenter;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout float vDepth;\nout float vPxPerM;\n{}",
        r#"
void main() {
  vec3 wPos = aPos + uTileRelCenter;
  vWorld = wPos;
  vNormal = aNormal;
  vDepth = aDepth;
  float dist = distance(uCamPosAlt.xyz, wPos);
  vPxPerM = dist * 2.0 * uCamFwdFov.w / max(uProjParams.w, 1.0);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

pub fn sea_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform sampler2D uSkyViewLut;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin float vDepth;\nin float vPxPerM;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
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
  vec3 detailP = vWorld + uOriginModMobile.xyz;

  if (camAltKm < 0.002) {
    vec3 faceN = cross(dFdx(vWorld), dFdy(vWorld));
    float fnLen = length(faceN);
    if (fnLen > 1e-9 && abs(dot(faceN / fnLen, up)) < 0.5) discard;
  }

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

    float gustAmp = mix(0.28, 1.22, windPatch) * clamp(vDepth / 16.0, 0.22, 1.0);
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

    unresolvedVar = ((1.0 - wMid) * 0.28 + (1.0 - wFine) * 0.42) * gustAmp;
    g -= N0 * dot(g, N0);
    float gLen = length(g);
    if (gLen > 0.46) g *= (0.46 / gLen);
    N = normalize(N0 - g * 0.68);
  }

  float sunH = dot(up, sunDir);
  float planetLit = (atmoRaySphere(roKm, sunDir, ATMO_RE - 0.08).x > 0.0) ? 0.0 : 1.0;
  vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
  vec3 sunIrrad = sunTrans * sunInt * 0.135;
  vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * sunInt;
  float dayAmt = smoothstep(-0.14, 0.14, sunH);

  if (!gl_FrontFacing) {
    float cosUp = max(dot(-N, V), 0.0);
    float snell = smoothstep(0.56, 0.74, cosUp);
    vec3 refrDir = normalize(-V + N * 0.24);
    if (dot(refrDir, up) < 0.02) refrDir = normalize(refrDir + up * (0.02 - dot(refrDir, up)));
    vec3 refrSky = (camAltKm < 90.0) ? texture(uSkyViewLut, skyDirToUv(refrDir, camUp, sunDir)).rgb : skyMs * 0.55;
    vec3 windowCol = (refrSky * vec3(0.62, 0.92, 1.0) + sunIrrad * pow(max(dot(-V, sunDir), 0.0), 20.0) * 2.8) * (0.20 + 0.80 * dayAmt);
    vec3 tirCol = vec3(0.012, 0.085, 0.125) * (sunIrrad * max(sunH, 0.05) * 0.45 + max(skyMs * 0.35, vec3(0.003)) * dayAmt);
    fragColor = vec4(max(mix(tirCol, windowCol, snell), vec3(0.0)), 1.0);
    return;
  }

  vec3 ultraShallow = vec3(0.085, 0.36, 0.35);
  vec3 midTeal      = vec3(0.016, 0.115, 0.160);
  vec3 deepSapphire = mix(vec3(0.0025, 0.015, 0.052), vec3(0.0055, 0.026, 0.068), windPatch * 0.45);
  vec3 bodyAlbedo = mix(mix(ultraShallow, midTeal, 1.0 - exp(-vDepth / 10.0)), deepSapphire, 1.0 - exp(-vDepth / 58.0));

  float ndl = max(dot(N0, sunDir), 0.0);
  float cloudVis = evalCloudShadow(roKm, up, sunDir, timeSec, uFlags.y, camAltKm);
  float sunVis = ((ndl > 0.001) ? sampleSunShadow(vWorld, N0, sunDir) : 1.0) * cloudVis;
  vec3 waterCol = bodyAlbedo * (sunIrrad * ndl * sunVis + max(skyMs * 0.50, vec3(0.002, 0.004, 0.009)) * (0.06 + 0.94 * dayAmt));

  float backScatter = pow(clamp(dot(V, -sunDir + N * 0.45), 0.0, 1.0), 3.0);
  waterCol += vec3(0.02, 0.24, 0.22) * clamp(waveCrest * 1.4, 0.0, 1.0) * (0.35 + 0.65 * backScatter) * sunIrrad * sunVis * 0.55;

  float ndv = max(dot(N, V), 0.001);
  float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
  vec3 R = reflect(-V, N);
  if (dot(R, up) < 0.02) R = normalize(R + up * (0.02 - dot(R, up)));
  vec3 envRefl = (camAltKm < 90.0) ? texture(uSkyViewLut, skyDirToUv(R, camUp, sunDir)).rgb : skyMs * 0.42;

  float rough = clamp(0.065 + unresolvedVar * 0.24 + windPatch * 0.04, 0.05, 0.48);
  vec3 H = normalize(sunDir + V);
  float ndh = max(dot(N, H), 0.0);
  float a2 = rough * rough * rough * rough;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / max(ATMO_PI * denom * denom, 1e-5);
  vec3 sunGlitter = sunIrrad * D * fresnel * ndl * sunVis * 0.26;

  // Delicate organic shoreline surf foam (soft lacy breakup, no thick chalky ring across bays/estuaries!)
  float foamNoise = (wMid > 0.01) ? pNoise3Grad(detailP * (1.0 / 16.0) - vec3(timeSec * 0.08), 256.0).x : 0.5;
  float surfFoam = (1.0 - smoothstep(0.0, 2.6, vDepth))
                 * (0.45 + 0.55 * sin(vDepth * 3.1 - timeSec * 2.2 + foamNoise * 3.5))
                 * smoothstep(0.28, 0.78, foamNoise);
  vec3 col = mix(waterCol, envRefl, fresnel * 0.88) + sunGlitter;
  col = mix(col, vec3(0.88, 0.92, 0.95) * (sunIrrad * ndl * sunVis + skyMs * 0.45), clamp(surfFoam * 0.52, 0.0, 0.62));

  float spaceCloudW = smoothstep(45.0, 260.0, camAltKm) * uFlags.y;
  if (spaceCloudW > 0.01) {
    float cov = evalOrbitalCloudCover(up, timeSec);
    vec3 cloudCol = vec3(0.95, 0.97, 1.0) * (sunIrrad * max(dot(up, sunDir), 0.0) * 1.1 + skyMs * 0.35 * dayAmt);
    col = mix(col, cloudCol, cov * spaceCloudW * 0.88);
  }

  fragColor = vec4(max(col, vec3(0.0)), 1.0);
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
  float Rr = 1.4 * R;
  if (r < R) {
    float t = r / R;
    return vec2(D * (t * t - 1.0), 2.0 * D * r / (R * R));
  }
  if (r < Rr) {
    float Rm = 1.2 * R;
    float W = 0.2 * R;
    float u = (r - Rm) / W;
    return vec2(H * (1.0 - u * u), -2.0 * H * u / W);
  }
  return vec2(0.0, 0.0);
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
  float R = baseR * (0.28 + 0.92 * sizeRnd * sizeRnd);
  float D = R * depthK * (0.75 + 0.65 * fract(rnd * 7.13));
  float H = R * rimK;
  vec2 pr = mCraterProfile(r, R, D, H);

  float t = clamp(r / max(R, 1e-5), 0.0, 1.0);
  ao = (r < R) ? -(1.0 - t * t) : 0.0;
  float ring = exp(-pow((r - 1.14 * R) / (0.16 * R), 2.0));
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
  float pxM = max(mix(mix(pxMin * 1.35, pxMax * 0.72, 0.55), pxMax * 1.20, grazeT), 1e-4);
  float pxOrb = max(vPxPerM, pxMax * 0.90);
  float grazeNorm = 0.18 + 0.82 * smoothstep(0.02, 0.28, ndv0);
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
    vec3 g = n64.yzw * (0.42 * wMacro);
    float grit = (n64.x - 0.5) * 0.28 * wMacro;
    if (wFine > 0.001) {
      vec4 n16 = pNoise3Grad(dp * (1.0 / 16.0), 256.0);
      g += n16.yzw * (0.46 * wFine);
      grit += (n16.x - 0.5) * 0.26 * wFine;
      warpCrater = n16.yzw * (0.10 * wFine);
    }
    if (wMic > 0.001) {
      vec4 n4 = pNoise3Grad(dp * (1.0 / 4.0), 1024.0);
      g += n4.yzw * (0.44 * wMic);
      grit += (n4.x - 0.5) * 0.24 * wMic;
    }
    if (wPeb > 0.001) {
      vec4 n1 = pNoise3Grad(dp * (1.0 / 1.0), 4096.0);
      // Sharp basaltic pebble & fractured rock flecks
      float rockFleck = smoothstep(0.66, 0.86, n1.x) * 0.22 - smoothstep(0.34, 0.14, n1.x) * 0.24;
      g += n1.yzw * (0.40 * wPeb);
      grit += ((n1.x - 0.5) * 0.20 + rockFleck) * wPeb;
    }
    if (wUltra > 0.001) {
      vec4 n025 = pNoise3Grad(dp * (1.0 / 0.25), 16384.0);
      g += n025.yzw * (0.30 * wUltra);
      grit += (n025.x - 0.5) * 0.16 * wUltra;
      sparkle = pow(max(0.0, n025.x - 0.64) / 0.36, 5.5) * grazeNorm;
    }
    g *= grazeNorm;
    g -= N0 * dot(g, N0);
    // Clamp total micro-regolith slope so flat ground never flips 75 deg into harsh 1-bit black puddles!
    float gLen = length(g);
    float maxG = 0.58 * grazeNorm;
    if (gLen > maxG) g *= (maxG / gLen);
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
    gCrater += gc * (0.78 * wC256);
    aoSum += ao * 0.85 * wC256;
    rimSum += rim * 0.58 * wC256;
  }
  if (wC32 > 0.002) {
    float ao, rim;
    vec3 gc = mCraterOctave(dp * (1.0 / 32.0) + warpCrater * 0.55, 128.0, 0.34, 0.32, 0.068, ao, rim);
    gCrater += gc * (0.72 * wC32);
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
  if (abs(gCrater.x) + abs(gCrater.y) + abs(gCrater.z) > 1e-6) {
    gCrater *= grazeNorm;
    gCrater -= N0 * dot(gCrater, N0);
    float gcLen = length(gCrater);
    float maxGc = 0.65 * grazeNorm;
    if (gcLen > maxGc) gCrater *= (maxGc / gcLen);
    N = normalize(N - gCrater);
  }
  albedo *= clamp(1.0 + (aoSum * 0.42 + rimSum * 0.24) * grazeContrast, 0.48, 1.46);

  // 4. Hapke / Lommel-Seeliger dusty lunar reflectance + C-inf soft-knee micro-relief + crisp macro crater shadows!
  float ndlMacro = dot(N0, L);
  float macroLit = smoothstep(-0.02, 0.06, ndlMacro);
  float ndlS = dot(N, L);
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
  float opp = pow(max(dot(V, L), 0.0), 10.0) * 0.26 * ndlSoft * moonVis;

  // Balanced Linear HDR sunlit regolith (preserves full micro-contrast under AgX!) + subtle cool earthshine
  vec3 col = albedo * (0.004 + (diff + regolithBounce + opp) * 1.44) + vec3(0.002, 0.003, 0.006);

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
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vLocal;\nout vec3 vLocalNorm;\nout vec2 vMatAo;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vSeed;\nout float vStyleZone;\nout vec2 vLodFar;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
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
  vec3 wNorm = normalize(rx * aNormal.x + up * aNormal.y + rz * aNormal.z);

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
  vLocalNorm = aNormal;
  vMatAo = aMatAo;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.08 + 0.92 * dayAmt);
  vSeed = iScaleYRotSeedKind.z;
  vStyleZone = iScaleYRotSeedKind.w;
  vLodFar = vec2(lodAlpha, farAlpha);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// World-Space Batched Vertex Shader for Tier-0 High-Detail Enterable Hero Buildings (17-float stride):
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
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vLocal;\nout vec3 vLocalNorm;\nout vec2 vMatAo;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vSeed;\nout float vStyleZone;\nout vec2 vLodFar;\n\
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

  vec3 wPos = aPos;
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
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.08 + 0.92 * dayAmt);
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
     void main() { gl_Position = uLightVP * vec4(aPos, 1.0); }\n"
        .to_string()
}

/// Translucent Architectural Glass Window Shader for Tier-0 Enterable Hero Buildings (1-draw-call blended glass!).
pub fn hero_glass_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vLocal;\nin vec3 vLocalNorm;\nin vec2 vMatAo;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vSeed;\nin float vStyleZone;\nin vec2 vLodFar;\n\
         out vec4 fragColor;\n",
    ) + r#"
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
  fragColor = vec4(max(col, vec3(0.0)), alpha);
}
"#
}

/// Dedicated 2-Tier Forest Tree Vertex Shader (9-float vertex stride: `loc 2 = vec3(u, v, part)`):
/// - Hoists atmosphere LUTs + drifting cloud shadows to vertex stage (~3x faster fragment shader!)
/// - Behind-camera frustum culling + seamless Near 3D <-> Far Impostor crossfade (`uLodParams`)
/// - Flowing wind sway synced 1:1 with meadow wind gusts (`evalWindGust`)!
pub fn tree_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec3 aUvPart;\n\
         layout(location = 3) in vec4 iPosScaleXZ;\n\
         layout(location = 4) in vec4 iScaleYRotSeedKind;\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         uniform vec4 uLodParams; // x = fadeIn0, y = fadeIn1, z = fadeOut0, w = fadeOut1 (m)\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout vec2 vUv;\nout float vPart;\nout float vHeightFrac;\nout float vSeed;\nout float vKind;\nout vec2 vLodFar;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 toTree = iPosScaleXZ.xyz - uCamPosAlt.xyz;
  float instDist = length(toTree);
  // Fast behind-camera rejection (skips ~55% of off-screen forest trees before rasterization!)
  if (instDist > 45.0 && dot(toTree, uCamFwdFov.xyz) < -38.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float maxDist = max(uCamUpPad.w, 1200.0);
  float lodIn  = (uLodParams.y > uLodParams.x) ? smoothstep(uLodParams.x, uLodParams.y, instDist) : 1.0;
  float lodOut = (uLodParams.w > uLodParams.z) ? (1.0 - smoothstep(uLodParams.z, uLodParams.w, instDist)) : 1.0;
  float lodAlpha = lodIn * lodOut;

  // Continuous 4-tier seed thinning (100% -> 50% -> 25% -> 12%, matches `gpu_scatter.rs` 1:1!)
  // Covers 15.5-19 km mountain ranges with LOWER GPU load than dense mid-only forests!
  float tier = fract(iScaleYRotSeedKind.z * 17.31 + 0.13);
  float treeMaxD;
  float farBroadenXZ = 1.0;
  float farBroadenY = 1.0;
  if (tier >= 0.88) {
    // Top 12% ultra-far mountain canopy clusters reach 68%..100% of maxDist
    float sub = (tier - 0.88) / 0.12;
    treeMaxD = maxDist * (0.68 + 0.32 * sub);
    float bt = smoothstep(1600.0, 10500.0, instDist);
    farBroadenXZ = 1.0 + 1.25 * bt;
    farBroadenY  = 1.0 + 0.28 * bt;
  } else if (tier >= 0.75) {
    // Upper 13% far ridge canopy clusters reach 44%..68% of maxDist
    float sub = (tier - 0.75) / 0.13;
    treeMaxD = maxDist * (0.44 + 0.24 * sub);
    float bt = smoothstep(1600.0, 7500.0, instDist);
    farBroadenXZ = 1.0 + 0.80 * bt;
    farBroadenY  = 1.0 + 0.18 * bt;
  } else if (tier >= 0.50) {
    // Mid 25% trees smoothly fade out across 22%..44% of maxDist
    float sub = (tier - 0.50) * 4.0;
    treeMaxD = maxDist * (0.22 + 0.22 * sub);
    float bt = smoothstep(1600.0, 4800.0, instDist);
    farBroadenXZ = 1.0 + 0.40 * bt;
    farBroadenY  = 1.0 + 0.08 * bt;
  } else {
    // Understory 50% trees smoothly fade out across 10%..22% of maxDist
    float sub = tier * 2.0;
    treeMaxD = maxDist * (0.10 + 0.12 * sub);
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

  float hNorm = clamp(aPos.y, 0.0, 1.0);
  float timeSec = uPlanetUpTime.w;
  if (aUvPart.z > 0.15 && instDist < 1600.0) {
    float flex = hNorm * hNorm;
    vec3 worldAnchor = iPosScaleXZ.xyz + uOriginModMobile.xyz;
    float gustPhase = dot(worldAnchor, east * 0.042 - south * 0.028) - timeSec * 1.45;
    float gust = 0.55 + 0.45 * sin(gustPhase) * cos(gustPhase * 0.43 + iScaleYRotSeedKind.z * 6.283);
    float flutter = sin(timeSec * 2.5 + iScaleYRotSeedKind.z * 19.7 + localScaled.x * 0.65) * 0.14;
    vec3 windDir = normalize(east * 0.84 - south * 0.54);
    vec3 windSide = cross(up, windDir);
    float windFade = 1.0 - smoothstep(1000.0, 1600.0, instDist);
    wPos += (windDir * (0.34 * gust) + windSide * flutter) * flex * windFade;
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
  vNormal = normalize(rx * aNormal.x + up * aNormal.y + rz * aNormal.z);
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.46, vec3(0.002, 0.004, 0.008)) * (0.08 + 0.92 * dayAmt);
  vUv = aUvPart.xy;
  vPart = aUvPart.z;
  vHeightFrac = hNorm;
  vSeed = iScaleYRotSeedKind.z;
  vKind = iScaleYRotSeedKind.w;
  vLodFar = vec2(lodAlpha, farAlpha);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// Procedural Multi-Species Foliage & Impostor Fragment Shader:
/// - Bark trunks/branches: furrowed vertical bark grain
/// - Conifer cards (`vKind > 0.5`): feathery alpha-cutout pine needle bough sprays
/// - Broadleaf cards (`vKind <= 0.5`): organic scalloped multi-leaf cluster cards with sunlit gaps
/// - Far Impostor mode (`uImpostor > 0.5`): 1:1 pine / broadleaf full-tree silhouette card!
pub fn tree_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n\
         uniform float uImpostor;\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin vec2 vUv;\nin float vPart;\nin float vHeightFrac;\nin float vSeed;\nin float vKind;\nin vec2 vLodFar;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  // Complementary screen-space IGN dithered LOD crossfade (ZERO tree height shrinking or sprouting!)
  float lodAlpha = vLodFar.x;
  float farAlpha = vLodFar.y;
  if (lodAlpha < 0.995 || farAlpha < 0.995) {
    float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    if (uImpostor < 0.5) {
      if (lodAlpha < 0.995 && dither >= lodAlpha) discard;
    } else {
      if (lodAlpha < 0.995 && dither < (1.0 - lodAlpha)) discard;
      if (farAlpha < 0.995 && dither >= farAlpha) discard;
    }
  }

  vec3 sunDir = uSunDirInt.xyz;
  vec3 up = uPlanetUpTime.xyz;
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  float dist = distance(uCamPosAlt.xyz, vWorld);

  float isLeaf = smoothstep(0.10, 0.42, vPart);
  float boughAo = mix(1.0, clamp(vPart, 0.48, 1.0), isLeaf);
  float leafVar = 0.5;
  vec2 cardP = vUv * 2.0 - 1.0;

  if (uImpostor > 0.5) {
    // Ultra-light 4-tri distant tree silhouette card matching the 3D conifer / broadleaf 1:1!
    float ax = abs(cardP.x);
    float y = vUv.y;
    float wNoise = nVal2(vec2(vUv.x * 7.0 + vSeed * 19.0, y * 9.0 + vSeed * 11.0));
    if (vKind > 0.5) {
      // Conifer: narrow dark trunk at bottom + jagged 5-tier spruce spire!
      bool inTrunk = (y < 0.24) && (ax < 0.11);
      float tierWave = 0.16 * sin(y * 28.0 + vSeed * 6.28);
      float maxW = clamp((1.02 - y) * 0.96 + tierWave + (wNoise - 0.5) * 0.26, 0.0, 0.96);
      bool inCrown = (y >= 0.18) && (ax < maxW);
      if (!inTrunk && !inCrown) discard;
      isLeaf = inCrown ? 1.0 : 0.0;
      boughAo = clamp(0.48 + 0.52 * y, 0.45, 1.0);
    } else {
      // Broadleaf: short dark trunk + organic billowing oak/birch dome!
      bool inTrunk = (y < 0.42) && (ax < 0.10);
      vec2 dc = vec2(cardP.x * 1.06, (y - 0.66) * 2.55);
      float rad = length(dc) + (wNoise - 0.5) * 0.34;
      bool inCrown = (y >= 0.26) && (rad < 0.94);
      if (!inTrunk && !inCrown) discard;
      isLeaf = inCrown ? 1.0 : 0.0;
      boughAo = clamp(0.46 + 0.54 * (1.0 - rad * 0.55) * y, 0.42, 1.0);
    }
    leafVar = wNoise;
  } else if (isLeaf > 0.1) {
    // Detailed 3D foliage cards: crisp needle-spray fronds (conifer) vs connected fine-leaf clusters (broadleaf)!
    float n1 = nVal2(vUv * 5.6 + vec2(vSeed * 17.3, vPart * 9.1));
    float n2 = nVal2(vUv * 13.5 + vec2(vSeed * 31.7, vHeightFrac * 13.4));
    float n3 = nVal2(vUv * 28.0 + vec2(vSeed * 53.1, vPart * 21.7));
    if (vKind > 0.5) {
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
      float ang = atan(cardP.y, cardP.x) + vSeed * 6.283;
      float lobes = 0.15 * sin(ang * 5.0 + n1 * 2.4) + 0.09 * cos(ang * 11.0 + n2 * 2.8) + 0.045 * sin(ang * 21.0 + n3 * 3.0);
      float edgeLim = clamp(0.84 + lobes, 0.54, 0.96);
      float gap = n1 * 0.55 + n2 * 0.45;
      if (r > edgeLim || (r > 0.38 && r < edgeLim - 0.14 && gap < 0.23)) discard;
      leafVar = n1 * 0.36 + n2 * 0.34 + n3 * 0.30;
      boughAo *= clamp(0.66 + 0.34 * (1.0 - r * 0.48), 0.44, 1.0);
    }
  }

  vec3 N = normalize(vNormal);
  if (isLeaf > 0.1 && dot(N, V) < 0.0) N = -N;
  // Crisp micro-leaf normal variation across foliage cards so individual leaves & needles catch sunlight!
  if (isLeaf > 0.1 && uImpostor < 0.5) {
    vec3 tang = normalize(cross(abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N));
    vec3 bitang = cross(N, tang);
    N = normalize(N + tang * (cardP.x * 0.38 + (leafVar - 0.5) * 0.52) + bitang * (cardP.y * 0.34 + (leafVar - 0.5) * 0.28));
  }

  // Deeply furrowed bark + mossy base + rich multi-species woodland palette (spruce, pine, oak, birch, autumn!)
  float barkRidge = nVal2(vec2(vUv.x * 26.0 + vSeed * 9.0, vUv.y * 5.0));
  float barkFine  = nVal2(vec2(vUv.x * 52.0 + vSeed * 17.0, vUv.y * 14.0));
  float barkFissure = 0.58 + 0.54 * barkRidge + 0.22 * (barkFine - 0.5);
  vec3 darkBark = mix(vec3(0.14, 0.098, 0.068), vec3(0.24, 0.175, 0.122), vSeed) * barkFissure;
  // Subtle green moss along the lower trunk base
  float mossBase = smoothstep(0.30, 0.02, vHeightFrac) * smoothstep(0.45, 0.80, barkRidge);
  darkBark = mix(darkBark, vec3(0.095, 0.155, 0.058), mossBase * 0.45);
  // Occasional pale silvery birch bark with horizontal dark lenticels on broadleaf trees
  float birchBand = smoothstep(0.22, 0.32, nVal2(vec2(vUv.x * 4.5 + vSeed * 5.0, vUv.y * 28.0)));
  vec3 birchBark = vec3(0.56, 0.53, 0.47) * (0.62 + 0.38 * birchBand);
  vec3 bark = mix(darkBark, birchBark, (1.0 - vKind) * smoothstep(0.76, 0.88, vSeed));

  vec3 conifer = mix(vec3(0.036, 0.118, 0.044), vec3(0.088, 0.198, 0.062), vSeed);
  vec3 broadleaf = mix(vec3(0.082, 0.215, 0.048), vec3(0.195, 0.315, 0.072), vSeed);
  vec3 goldenCrown = vec3(0.32, 0.25, 0.058);
  broadleaf = mix(broadleaf, goldenCrown, smoothstep(0.84, 0.99, vSeed) * 0.62);
  vec3 leaf = mix(broadleaf, conifer, vKind);
  leaf *= (0.68 + 0.62 * leafVar) * mix(0.78, 1.20, vHeightFrac);
  vec3 albedo = mix(bark, leaf, isLeaf);

  // Vertex-lit atmosphere & cloud shadows + near cascaded shadows + PROSPECT backlit SSS + crownBounce!
  float sunH = dot(up, sunDir);
  float ndlRaw = dot(N, sunDir);
  float ndl = clamp((ndlRaw + 0.28) / 1.28, 0.0, 1.0);
  float sunVis = (uImpostor < 0.5 && dist < 820.0) ? mix(0.32, 1.0, sampleSunShadow(vWorld, up, sunDir)) : 1.0;
  float crownAO = clamp((0.36 + 0.64 * vHeightFrac) * boughAo, 0.28, 1.0);

  float backScatter = pow(max(dot(-sunDir, V), 0.0), 3.5);
  float leafTrans = isLeaf * (0.30 * max(-ndlRaw, 0.0) + 0.54 * backScatter * (0.45 + 0.55 * vHeightFrac))
                  * smoothstep(-0.04, 0.16, sunH);
  vec3 crownBounceCol = vSunLit * (0.44 * (1.0 - crownAO) * sqrt(crownAO)) * kFoliageAlbedo * isLeaf;

  vec3 H = normalize(sunDir + V);
  float rough = mix(0.88, mix(0.50, 0.76, vKind), isLeaf);
  float spec = pow(max(dot(N, H), 0.0), mix(34.0, 10.0, rough)) * mix(0.03, 0.20, isLeaf) * max(ndlRaw, 0.0) * sunVis;

  vec3 ambSky = vAmbSky * multiBounceAO(crownAO, albedo);
  vec3 col = albedo * (vSunLit * ndl * sunVis + ambSky)
           + albedo * kLeafTransmission * (vSunLit * leafTrans * sunVis * 0.68)
           + albedo * crownBounceCol
           + vSunLit * spec;
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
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
         in vec3 vWorld;\nin vec3 vNormal;\nin vec3 vLocal;\nin vec3 vLocalNorm;\nin vec2 vMatAo;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vSeed;\nin float vStyleZone;\nin vec2 vLodFar;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{}",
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
  int zone  = int(floor((vStyleZone + 0.5) / 8.0));
  float s2 = fract(vSeed * 13.71 + 0.19);

  // Face-tangent 2D coordinates (NEVER evaluates floor() along the face's normal axis -> 100% ZERO wall flicker!)
  vec3 ln = normalize(vLocalNorm);
  vec3 absLn = abs(ln);
  vec2 surfUv = (absLn.x > 0.55) ? vec2(vLocal.z, vLocal.y)
              : ((absLn.y > 0.55) ? vec2(vLocal.x, vLocal.z) : vec2(vLocal.x, vLocal.y));
  // Smooth distance-filtered micro-detail fade (crisp up close, 0 Moire shimmer at mid/far range!)
  float microFade = 1.0 - smoothstep(38.0, 195.0, camDist);
  float fineGrain = (bVal2(surfUv * 3.8 + vec2(vSeed * 17.0, float(style) * 5.0)) - 0.5) * 0.10 * microFade;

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
  } else {
    colFound = vec3(0.27, 0.27, 0.28);
    colWall  = (s2 < 0.38) ? vec3(0.52, 0.26, 0.19)
             : ((s2 < 0.72) ? vec3(0.64, 0.60, 0.54) : vec3(0.46, 0.48, 0.50));
    colAcc   = vec3(0.32, 0.33, 0.35);
    colRoof  = mix(vec3(0.21, 0.22, 0.25), vec3(0.32, 0.22, 0.18), vSeed);
    colTrim  = mix(vec3(0.18, 0.36, 0.26), vec3(0.56, 0.20, 0.16), step(0.5, vSeed));
  }

  if (zone == 0) {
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
    float isHero = step(uFarMode, -0.5);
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
    vec3 dadoCol = (zone == 0) ? vec3(0.46, 0.44, 0.41) : vec3(0.42, 0.28, 0.17);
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
    indoorBounce = 1.0;
  } else if (matId == 9) {
    // Hero Interior: Warm oak hardwood floor planks, staircases, reception desks & timber doors!
    vec2 pUv = vec2(surfUv.x * 4.2, surfUv.y * 0.65);
    float pId = floor(pUv.x);
    vec2 pF = fract(vec2(pUv.x, pUv.y + bHash(vec2(pId, 3.1)) * 3.0));
    float seam = smoothstep(0.04, 0.10, pF.x) * smoothstep(0.04, 0.10, 1.0 - pF.x)
               * smoothstep(0.02, 0.05, pF.y) * smoothstep(0.02, 0.05, 1.0 - pF.y);
    float grain = 0.88 + 0.22 * bVal2(vec2(surfUv.x * 16.0, surfUv.y * 2.2));
    float plankTone = 0.86 + 0.26 * bHash(vec2(pId, floor(pUv.y + bHash(vec2(pId, 3.1)) * 3.0)));
    vec3 oak = vec3(0.46, 0.30, 0.17) * grain * plankTone;
    albedo = mix(vec3(0.20, 0.13, 0.07), oak, seam);
    glossMask = 0.28 * seam;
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
  } else {
    // Hero Interior (`matId == 11`): Dark walnut / upholstered lounge furniture & shop counters!
    vec3 furnCol = (zone == 0) ? vec3(0.20, 0.24, 0.30)
                 : ((zone == 1) ? vec3(0.44, 0.22, 0.16)
                 : ((zone == 3) ? vec3(0.52, 0.38, 0.20) : vec3(0.24, 0.34, 0.26)));
    albedo = furnCol * (0.94 + 0.12 * bVal2(surfUv * 5.0));
    indoorBounce = 1.0;
  }

  float ndl = max(dot(N, sunDir), 0.0);
  // Push Hero recessed glass shadow sample `+0.68m` outward past its frame/cornice AND fade out
  // shadow-map sampling on grazing-angle faces (`ndl < 0.28`) -> ZERO diagonal shadow-acne flicker on upper windows!
  float shadowNdl = smoothstep(0.06, 0.28, ndl);
  vec3 shadowPos = (uFarMode < -0.5 && matId == 3) ? (vWorld + N * 0.68) : vWorld;
  float rawSunVis = (uFarMode < 0.5 && ndl > 0.04) ? sampleSunShadow(shadowPos, N, sunDir) : 1.0;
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
  vec3 cityDirect = (uFarMode < 0.5)
    ? evalCityLights(vWorld, N, V, mix(0.84, 0.24, max(glassMask, glossMask)), albedo)
    : vec3(0.0);
  float lowFloorBounce = (1.0 - smoothstep(2.0, 22.0, vLocal.y)) * (1.0 - indoorBounce) * nightCity;
  vec3 streetGlow = albedo * vec3(0.34, 0.22, 0.10) * lowFloorBounce * (zone == 0 ? 0.65 : 0.36);
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky * ao + warmIndoor) + vSunLit * spec + skyRefl + cityDirect + streetGlow + emissive;
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

/// 3D Organic Road, Inter-City Expressway & Elevated River Viaduct Vertex Shader (9-float stride).
pub fn road_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec3 aUvKind;\n\
         {FRAME_UBO_GLSL}\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vUvKind;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vFarAlpha;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 wPos = aPos;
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
  vUvKind = aUvKind;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.08 + 0.92 * dayAmt);
  vFarAlpha = farAlpha;
  gl_Position = uViewProj * vec4(wPos, 1.0);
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
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{}",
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

  vec3 albedo = asphalt;
  float rough = 0.58;

  if (kind == 9) {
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

  float ndl = max(dot(N, sunDir), 0.0);
  // Skip shadow-map lookup on distant roads (> 1.15 km, outside C0/C1 shadow cascades!)
  float camDist = distance(uCamPosAlt.xyz, vWorld);
  float sunVis = (ndl > 0.001 && camDist < 1150.0) ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), mix(36.0, 12.0, rough)) * mix(0.24, 0.05, rough) * ndl * sunVis;
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky) + vSunLit * spec;

  // Dynamic 3D streetlamp pools + Kabukicho / Hong Kong rain-damp wet asphalt neon mirror reflections at dusk/night!
  float night = smoothstep(0.18, -0.06, dot(uPlanetUpTime.xyz, sunDir));
  if (night > 0.005) {
    float effRough = rough;
    float wetPuddle = 0.0;
    if (kind != 3 && kind != 7) {
      float pA = pNoise3Grad(dp * 0.11, 512.0).x;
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
      float farBoost = mix(0.14, 1.10, smoothstep(95.0, 320.0, camDist));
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
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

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
         out vec3 vWorld;\nout vec3 vNormal;\nout vec4 vColFlag;\nout float vPhase;\nout float vMorphGlow;\nout vec3 vSunLit;\nout vec3 vAmbSky;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 fwd = normalize(iFwdPhase.xyz);
  vec3 up0 = normalize(iUpPad.xyz);
  vec3 right = normalize(cross(fwd, up0));
  vec3 trueUp = normalize(cross(right, fwd));

  vec3 lp = aPos;
  vec3 ln = aNormal;
  float flag = aColFlag.a;

  // Smooth GPU-animated bi-parting train/bus sliding doors (`flag = -11 / -12`),
  // hinged swinging car doors (`flag = -10`), Boids bird wings (`flag = -8 / -9`),
  // PlayerBuggy spinning/steering wheels (`flag = -4..-7`), and walking/sitting citizens (`flag = -2 / -3`)!
  if (flag < -10.5) {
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
    float wx = (flag < -4.5 && flag > -5.5) || (flag < -6.5) ? 1.02 : -1.02;
    float wz = (flag > -5.5) ? 1.38 : -1.38;
    float wy = 0.38;
    vec3 rel = lp - vec3(wx, wy, wz);
    float wheelPack = iTintPad.w;
    float spinAng = fract(wheelPack) * 6.2831853;
    float cs = cos(spinAng), sn = sin(spinAng);
    // 1. Spin wheel smoothly around local axle (+X) so top rolls forward (+Z)!
    rel = vec3(rel.x, rel.y * cs - rel.z * sn, rel.y * sn + rel.z * cs);
    ln = vec3(ln.x, ln.y * cs - ln.z * sn, ln.y * sn + ln.z * cs);
    // 2. Steer Front-Left (-4) & Front-Right (-5) wheels around kingpin (+Y) matching steering angle!
    if (flag > -5.5) {
      float steerNorm = floor(wheelPack) / 4095.0;
      float steerAng = (steerNorm * 2.0 - 1.0) * 0.70;
      float cy = cos(steerAng), sy = sin(steerAng);
      rel = vec3(rel.x * cy + rel.z * sy, rel.y, -rel.x * sy + rel.z * cy);
      ln = vec3(ln.x * cy + ln.z * sy, ln.y, -ln.x * sy + ln.z * cy);
    }
    lp = vec3(wx, wy, wz) + rel;
  } else if (flag < -1.5) {
    float sgn = (flag < -2.5) ? -1.0 : 1.0;
    float sitAmt = clamp(iTintPad.w, 0.0, 1.0);
    float strideAmp = (iTintPad.w < -0.5) ? 0.0 : (0.48 * (1.0 - sitAmt));
    float walkAng = sin(uPlanetUpTime.w * 7.2 + iFwdPhase.w) * strideAmp * sgn;
    float pivotY = (lp.y > 0.79) ? 1.32 : 0.78;
    // Seated / boarding pose bends legs forward onto car floor & arms toward steering wheel!
    float sitAng = (lp.y > 0.79) ? (-0.75 * sitAmt) : (-1.38 * sitAmt);
    float ang = walkAng + sitAng;
    float dy = lp.y - pivotY;
    float ca = cos(ang), sa = sin(ang);
    lp.y = pivotY + dy * ca - lp.z * sa;
    lp.z = dy * sa + lp.z * ca;
    ln = vec3(ln.x, ln.y * ca - ln.z * sa, ln.y * sa + ln.z * ca);
  }

  // Smooth GPU-animated 3D Buggy <-> Airplane mechanical transformation (`iUpPad.w`)!
  float morph = iUpPad.w;
  float morphGlow = 0.0;
  if (morph > 0.001) {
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
  if (flag < -0.5 && flag > -1.5) {
    col *= iTintPad.rgb; // painted car/bus/truck/train/jacket/animal/hull body!
  } else if (flag < -1.5 && flag > -3.5 && aPos.y > 0.79) {
    col *= iTintPad.rgb; // painted pedestrian sleeves!
  } else if (flag < -7.5 && flag > -9.5 && abs(aPos.x) < 0.85) {
    col *= iTintPad.rgb; // bird inner-wing plumage tint (dark wingtips stay crisp)!
  } else if (flag < -9.5 && flag > -10.5 && aPos.y < 0.96) {
    col *= iTintPad.rgb; // hinged car door lower painted panel!
  } else if (flag < -10.5 && aPos.y >= 1.24 && aPos.y <= 1.74) {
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
  vColFlag = vec4(col, flag);
  vPhase = iFwdPhase.w;
  vMorphGlow = morphGlow;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.52, vec3(0.003, 0.005, 0.012)) * (0.08 + 0.92 * dayAmt);
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// Instanced Living-City & 3rd-Person Voxel Actor Fragment Shader (PBR + Headlights + Brake Lights + Jet Exhaust).
pub fn actor_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec4 vColFlag;\nin float vPhase;\nin float vMorphGlow;\nin vec3 vSunLit;\nin vec3 vAmbSky;\n\
         out vec4 fragColor;\n{}",
        r#"
void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPosAlt.xyz - vWorld);
  vec3 sunDir = uSunDirInt.xyz;
  float sunH = dot(uPlanetUpTime.xyz, sunDir);
  float night = smoothstep(0.18, -0.06, sunH);

  vec3 albedo = vColFlag.rgb;
  float flag = vColFlag.a;
  vec3 emissive = vec3(0.0);
  float specStr = (flag < -0.5 && flag > -1.5) ? 0.42 : 0.20;
  float specPow = (flag < -0.5 && flag > -1.5) ? 46.0 : 24.0;

  if (flag > 2.5) {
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

  float ndl = max(dot(N, sunDir), 0.0);
  float camDist = distance(uCamPosAlt.xyz, vWorld);
  float sunVis = (ndl > 0.001 && camDist < 900.0) ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), specPow) * specStr * ndl * sunVis;
  vec3 cityDirect = (night > 0.005 && camDist < 320.0) ? evalCityLights(vWorld, N, V, 0.42, albedo) : vec3(0.0);
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky) + vSunLit * spec + cityDirect + emissive;
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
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
  vAmbSky = max(skyMs * 0.58, vec3(0.003, 0.005, 0.012)) * (0.08 + 0.92 * dayAmt);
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
pub fn prop_vs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n\
         layout(location = 0) in vec3 aPos;\n\
         layout(location = 1) in vec3 aNormal;\n\
         layout(location = 2) in vec4 aColEmis;\n\
         {FRAME_UBO_GLSL}\n\
         uniform vec2 uFadeRange;\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         out vec3 vWorld;\nout vec3 vNormal;\nout vec4 vColEmis;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vFarAlpha;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 wPos = aPos;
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
  vNormal = normalize(aNormal);
  vColEmis = aColEmis;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.50, vec3(0.003, 0.005, 0.011)) * (0.08 + 0.92 * dayAmt);
  vFarAlpha = farAlpha;
  gl_Position = uViewProj * vec4(wPos, 1.0);
}
"#
    )
}

/// 1-Draw-Call Batched 3D Streetscape Props Fragment Shader:
/// - PBR shading + sun shadows for galvanized masts, guardrails, blue/green guide signs, benches & hydrants
/// - Live GPU-animated 16-second orthogonal Red/Yellow/Green traffic lights (`emis 2..7`)
/// - Illuminated warm streetlamps & colorful neon commercial shop signs (`emis 1.0`) blooming at dusk/night!
pub fn prop_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n{SHADOW_COMMON_GLSL}\n{CITY_LIGHT_COMMON_GLSL}\n\
         in vec3 vWorld;\nin vec3 vNormal;\nin vec4 vColEmis;\nin vec3 vSunLit;\nin vec3 vAmbSky;\nin float vFarAlpha;\n\
         out vec4 fragColor;\n{}",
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
  vec3 albedo = baseCol;
  vec3 emissive = vec3(0.0);
  float specStr = 0.22;
  float specPow = 28.0;

  if (emisFlag > 13.5) {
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
    float rib = smoothstep(0.12, 0.52, abs(sin(dpL.y * 38.0)));
    float band = 0.78 + 0.28 * sin(dpL.y * 9.0);
    // Subtle dark brush-ink kanji stripe down front center of paper lantern
    float ink = smoothstep(0.88, 0.96, sin(dpL.x * 24.0 + dpL.z * 24.0) * sin(dpL.y * 16.0));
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
    float cyc = fract(uPlanetUpTime.w / 16.0);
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

  float ndl = max(dot(N, sunDir), 0.0);
  float camDist = distance(uCamPosAlt.xyz, vWorld);
  float sunVis = (ndl > 0.001 && camDist < 1200.0) ? sampleSunShadow(vWorld, N, sunDir) : 1.0;
  vec3 H = normalize(sunDir + V);
  float spec = pow(max(dot(N, H), 0.0), specPow) * specStr * ndl * sunVis;
  vec3 cityDirect = (night > 0.005 && camDist < 320.0) ? evalCityLights(vWorld, N, V, 0.55, albedo) : vec3(0.0);
  vec3 col = albedo * (vSunLit * ndl * sunVis + vAmbSky) + vSunLit * spec + cityDirect + emissive;
  fragColor = vec4(max(col, vec3(0.0)), 1.0);
}
"#
    )
}

/// Physical Low-Res Volumetric Cumulus + High-Altitude Wind-Streaked Cirrus Pass
/// (3-lobe Henyey-Greenstein silver linings + Monte-Carlo multi-scattering from `lightweightvk_ai`).
pub fn clouds_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uDepthTex;\n\
         uniform sampler2D uTransmittanceLut;\n\
         uniform sampler2D uMultiScatterLut;\n\
         in vec2 vUv;\nout vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{}",
        r#"
float readDistKm(vec2 uv, vec3 rd, out bool isSky) {
  float d = texture(uDepthTex, uv).r;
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

float sampleCloudDensity(vec3 pKm, float timeSec, float mobile) {
  float h = length(pKm) - ATMO_RE;
  float hNorm = clamp((h - 1.6) / 2.6, 0.0, 1.0);
  // Crisp cumulus profile: flat base, billowy rounded tops
  float hGrad = smoothstep(0.0, 0.16, hNorm) * (1.0 - smoothstep(0.65, 1.0, hNorm));
  if (hGrad <= 0.001) return 0.0;

  vec3 wind = vec3(timeSec * 0.012, 0.0, timeSec * 0.007);
  vec3 q = pKm * 0.24 + wind;
  float c0 = pNoise3Grad(q, 128.0).x;
  float c1 = pNoise3Grad(q * 2.4 + vec3(3.1, 7.2, 1.9), 256.0).x;
  float base = c0 * 0.68 + c1 * 0.32;
  float detailErode = 0.0;
  if (mobile < 0.5) {
    float c2 = pNoise3Grad(q * 5.4 + vec3(8.4, 2.1, 5.7), 512.0).x;
    float c3 = pNoise3Grad(q * 11.2 + vec3(2.3, 6.7, 9.1), 512.0).x;
    // Sculpt crisp cauliflower billow edges without eroding solid cloud cores
    detailErode = (1.0 - (c2 * 0.65 + c3 * 0.35)) * 0.16 * (1.0 - smoothstep(0.62, 0.85, base));
  }
  float d = smoothstep(0.49, 0.72, base - detailErode) * hGrad;
  return d * 1.05;
}

// High-altitude domain-warped sweeping cirrus plumes at 10.5 km (organic jetstream mares'-tails, zero ruler stripes!)
vec4 evalCirrusLayer(
  vec3 roKm, vec3 rd, float tSceneKm, vec3 sunDir, vec3 camUp,
  float timeSec, vec3 sunCol, vec3 ambCol, float phase3
) {
  const float R_CIRRUS = ATMO_RE + 10.5;
  vec2 hit = atmoRaySphere(roKm, rd, R_CIRRUS);
  float t = (hit.x > 0.0) ? hit.x : hit.y;
  if (t <= 0.0 || t >= tSceneKm || t > 165.0) return vec4(0.0);
  if (length(roKm) < R_CIRRUS && atmoRaySphere(roKm, rd, ATMO_RE).x > 0.0) return vec4(0.0);

  vec3 pKm = roKm + rd * t;
  vec3 upP = normalize(pKm);
  vec3 refA = (abs(upP.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, upP));
  vec3 north = cross(upP, east);
  vec3 relKm = pKm - camUp * R_CIRRUS;
  vec2 uv = vec2(dot(relKm, east), dot(relKm, north)) + vec2(timeSec * 0.045, timeSec * 0.022);
  vec2 q = mat2(0.84, -0.54, 0.54, 0.84) * uv;
  // Broad organic domain warp + patch mask creates scattered feathery cirrus wisps (zero parallel contrail stripes!)
  float w1 = pNoise3Grad(vec3(q.x * 0.016, 0.31, q.y * 0.016), 128.0).x;
  float w2 = pNoise3Grad(vec3(q.x * 0.024 + 4.7, 0.67, q.y * 0.024), 128.0).x;
  vec2 qw = q + vec2((w2 - 0.5) * 24.0, (w1 - 0.5) * 26.0);
  float patchMask = smoothstep(0.46, 0.74, pNoise3Grad(vec3(qw.x * 0.014, 0.19, qw.y * 0.014), 128.0).x);
  float n1 = pNoise3Grad(vec3(qw.x * 0.034, 0.53, qw.y * 0.052), 128.0).x;
  float n2 = pNoise3Grad(vec3(qw.x * 0.088 + n1 * 2.2, 0.81, qw.y * 0.135), 256.0).x;
  float wisps = patchMask * smoothstep(0.50, 0.84, n1 * 0.58 + n2 * 0.42) * smoothstep(0.28, 0.72, n2);
  if (wisps <= 0.002) return vec4(0.0);

  float fade = (1.0 - smoothstep(55.0, 145.0, t)) * smoothstep(0.04, 0.18, abs(dot(rd, upP)));
  float cosZ = abs(dot(rd, upP));
  float tau = wisps * 0.24 * fade / max(cosZ, 0.10);
  float T = exp(-tau);
  float alpha = clamp(1.0 - T, 0.0, 0.52);
  vec3 S = sunCol * (phase3 * 5.2 + 0.55) + ambCol * 0.85;
  return vec4(S * alpha, alpha);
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
  vec3 groundBounce = ambCol * vec3(0.42, 0.46, 0.36) * smoothstep(-0.08, 0.25, sunH);

  // High-altitude icy cirrus streaks (10.5 km) behind cumulus deck
  float altFadeAll = 1.0 - smoothstep(42.0, 64.0, camAltKm);
  vec4 cirrus = evalCirrusLayer(roKm, rd, tSceneKm, sunDir, camUp, timeSec, sunCol, ambCol, phase3);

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
    int steps = (mobile > 0.5) ? 18 : 28;
    float span = t1 - t0;
    float jitter = ign(gl_FragCoord.xy);
    float tPrev = t0;

    for (int i = 0; i < 28; i++) {
      if (i >= steps || trans < 0.02) break;
      float sNext = float(i + 1) / float(steps);
      float tNext = t0 + span * (0.48 * sNext + 0.52 * sNext * sNext);
      float dt = tNext - tPrev;
      float t = tPrev + dt * jitter;
      tPrev = tNext;
      vec3 p = roKm + rd * t;
      float dens = sampleCloudDensity(p, timeSec, mobile);
      if (dens > 0.002) {
        // Widening cone optical depth toward sun (sharp local silver linings + bulk self-shadow!)
        float odSun = sampleCloudDensity(p + sunDir * 0.32, timeSec, mobile) * 0.42
                    + sampleCloudDensity(p + sunDir * 0.95, timeSec, mobile) * 0.78
                    + sampleCloudDensity(p + sunDir * 2.10, timeSec, mobile) * 0.95;
        float tauSun = odSun * 1.55;
        float hFrac = clamp((length(p) - R_BOT) / 2.6, 0.0, 1.0);
        float tauUp = (1.0 - hFrac) * dens * 3.8;
        float tauDown = hFrac * dens * 3.8;

        // Single scattering (3-lobe HG silver lining) + Monte-Carlo multiple scattering + sky/ground diffusion!
        float single = exp(-tauSun) * phase3 * 9.5;
        float multi  = sunMultipleScat(tauSun, tauUp, tauDown, mu0) * 11.0;
        vec3 skyDiff = ambCol * skyShareScat(tauUp, tauDown)
                     + groundBounce * skyShareScat(tauDown, tauUp);
        vec3 scat = sunCol * (single + multi) + skyDiff;

        float stepExt = dens * dt * 0.92;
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
         in vec2 vUv;\n\
         out vec4 fragColor;\n\
         {ATMO_COMMON_GLSL}\n{}",
        r#"
float readLinearDistKm(vec2 uv, vec3 rd, out bool isSky) {
  float d = texture(uDepthTex, uv).r;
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
          vec3 skyLum = texture(uSkyViewLut, skyDirToUv(rd, camUp, sunDir)).rgb;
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
      vec3 atmoT;
      int apSteps = (camAltKm > 80.0) ? ((mobile > 0.5) ? 6 : 10) : ((mobile > 0.5) ? 3 : 5);
      vec3 atmoIn = integrateAtmosphere(uTransmittanceLut, uMultiScatterLut, roKm, rd, tSceneKm, sunDir, sunInt, apSteps, atmoT);
      col = col * atmoT + atmoIn;
    }
  }

  // Composite low-res Volumetric Cumulus Clouds with 4-tap soft tent filter (zero dither stripes!)
  if (uFlags.y > 0.5 && camAltKm < 65.0 && underwaterDepthM < 0.45) {
    vec2 ct = 0.70 / max(vec2(textureSize(uCloudTex, 0)), vec2(1.0));
    vec4 cloud = 0.25 * (
      texture(uCloudTex, vUv + vec2(-ct.x, -ct.y)) +
      texture(uCloudTex, vUv + vec2( ct.x, -ct.y)) +
      texture(uCloudTex, vUv + vec2(-ct.x,  ct.y)) +
      texture(uCloudTex, vUv + vec2( ct.x,  ct.y))
    );
    col = col * clamp(1.0 - cloud.a, 0.0, 1.0) + cloud.rgb;
  }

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
  col = agxPunchy(max(col, vec3(0.0)) * mix(1.18, 1.02, spaceT) * uFlags.w);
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
         out vec3 vWorld;\nout vec3 vNormal;\nout vec3 vColor;\nout vec3 vSunLit;\nout vec3 vAmbSky;\nout float vHeight;\nout float vBend;\nout float vFlower;\nout vec2 vBladeUv;\nout float vFadeAlpha;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{NATURE_COMMON_GLSL}\n{}",
        r#"
void main() {
  vec3 up = uPlanetUpTime.xyz;
  vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 east = normalize(cross(refA, up));
  vec3 north = cross(up, east);

  // Fast view-frustum behind-camera rejection (skips ~60% of 360-deg ring vertices immediately!)
  vec3 toTuft = iPosH.xyz - uCamPosAlt.xyz;
  float dist = length(toTuft);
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
  float distFade = 1.0 - smoothstep(fadeMax * 0.56, fadeMax, fadeDist);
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
  float tuftRad = isCenterStalk ? 0.0 : (0.16 + 0.36 * smoothstep(14.0, 155.0, dist));
  vec3 bladeFwd = east * cos(rot) + north * sin(rot);
  vec3 bladeSide = cross(up, bladeFwd);
  vec3 basePos = iPosH.xyz + bladeFwd * tuftRad;

  float widthRnd = fract(sin(iParams.x * 53.1 + iPosH.w * 29.7) * 43758.5453);
  float baseW = 0.068 + 0.030 * widthRnd;
  float distW = 1.0 + 3.2 * smoothstep(12.0, 155.0, dist);
  float distH = 1.0 + 0.45 * smoothstep(18.0, 150.0, dist);
  float taper = hasBloom
    ? (1.0 + 1.05 * sin(clamp((t - 0.62) / 0.38, 0.0, 1.0) * ATMO_PI))
    : (1.0 - 0.80 * t * t);
  float widthM = baseW * distW * taper;
  // Keep blade height mostly stable during dither fade-in so grass dissolves seamlessly instead of popping up!
  float heightM = iPosH.w * hMul * distH * (hasBloom ? 1.04 : 1.0) * mix(0.72, 1.0, distFade);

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
  float arcAngle = bendAmt * t;
  float arcH = (arcAngle > 1e-3) ? (sin(arcAngle) / arcAngle) * t * heightM : t * heightM;
  float arcY = cos(arcAngle * 0.82) * t * heightM;
  float bendHoriz = (1.0 - cos(arcAngle)) * heightM * 0.82;

  vec3 wPos = basePos
            + spanDir * (xSide * widthM * 0.5)
            + up * arcY
            + bendDir * (bendHoriz + 0.14 * arcH * t);

  vec3 tangent = normalize(bendDir * sin(arcAngle) + up * cos(arcAngle));
  vec3 bladeN = normalize(cross(bladeSide, tangent) + bladeSide * (xSide * 0.45));
  if (dot(bladeN, up) < 0.0) bladeN = -bladeN;
  vec3 N = normalize(mix(bladeN, up, smoothstep(10.0, 44.0, dist)));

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
  vec3 baseDry  = vec3(0.195, 0.220, 0.078);
  vec3 tipDry   = vec3(0.385, 0.395, 0.142);
  vec3 baseCol = mix(baseDry, baseLush, moist);
  vec3 tipCol  = mix(tipDry, tipLush, moist);
  float varTint = 0.88 + 0.24 * fract(sin(rot * 17.3) * 43758.5453);
  vec3 col = mix(baseCol, tipCol, smoothstep(0.0, 0.90, t)) * varTint;
  if (hasBloom) {
    vec3 flCol = (flower < 0.42) ? vec3(0.98, 0.80, 0.08)
               : ((flower < 0.78) ? vec3(0.98, 0.97, 0.93) : vec3(0.80, 0.46, 0.90));
    col = mix(col, flCol, smoothstep(0.64, 0.74, t));
  }

  vWorld = wPos;
  vNormal = N;
  vColor = col;
  vSunLit = sunIrrad * cloudVis;
  vAmbSky = max(skyMs * 0.48, vec3(0.002, 0.004, 0.009)) * (0.07 + 0.93 * dayAmt);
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

/// Depth-only vertex shader for Batched Instanced 3D City Buildings & Forest Trees in Shadow Maps.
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
         uniform mat4 uLightVP;\n{}",
        r#"
void main() {
  vec3 fwd = normalize(iFwdPhase.xyz);
  vec3 up0 = normalize(iUpPad.xyz);
  vec3 right = normalize(cross(fwd, up0));
  vec3 trueUp = normalize(cross(right, fwd));

  vec3 lp = aPos;
  float flag = aColFlag.a;
  if (flag < -10.5) {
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
    float wx = (flag < -4.5 && flag > -5.5) || (flag < -6.5) ? 1.02 : -1.02;
    float wz = (flag > -5.5) ? 1.38 : -1.38;
    float wy = 0.38;
    vec3 rel = lp - vec3(wx, wy, wz);
    float wheelPack = iTintPad.w;
    float spinAng = fract(wheelPack) * 6.2831853;
    float cs = cos(spinAng), sn = sin(spinAng);
    rel = vec3(rel.x, rel.y * cs - rel.z * sn, rel.y * sn + rel.z * cs);
    if (flag > -5.5) {
      float steerNorm = floor(wheelPack) / 4095.0;
      float steerAng = (steerNorm * 2.0 - 1.0) * 0.70;
      float cy = cos(steerAng), sy = sin(steerAng);
      rel = vec3(rel.x * cy + rel.z * sy, rel.y, -rel.x * sy + rel.z * cy);
    }
    lp = vec3(wx, wy, wz) + rel;
  } else if (flag < -1.5) {
    float sgn = (flag < -2.5) ? -1.0 : 1.0;
    float sitAmt = clamp(iTintPad.w, 0.0, 1.0);
    float strideAmp = (iTintPad.w < -0.5) ? 0.0 : (0.48 * (1.0 - sitAmt));
    float walkAng = sin(uPlanetUpTime.w * 7.2 + iFwdPhase.w) * strideAmp * sgn;
    float pivotY = (lp.y > 0.79) ? 1.32 : 0.78;
    float sitAng = (lp.y > 0.79) ? (-0.75 * sitAmt) : (-1.38 * sitAmt);
    float ang = walkAng + sitAng;
    float dy = lp.y - pivotY;
    float ca = cos(ang), sa = sin(ang);
    lp.y = pivotY + dy * ca - lp.z * sa;
    lp.z = dy * sa + lp.z * ca;
  }

  float morph = iUpPad.w;
  if (morph > 0.001) {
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
         uniform vec4 uTaaParams; // x = reset(0/1), y = baseAlpha, z = mobile, w = unused\n\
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
  float d = texture(uDepthTex, uv).r;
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
  vec3 prevPos = isSky
    ? (uCamPosAlt.xyz + rd * 50000.0 + uDeltaOrigin)
    : (uCamPosAlt.xyz + rd * distM + uDeltaOrigin);
  vec4 prevClip = uPrevViewProj * vec4(prevPos, 1.0);
  vec2 prevUv = (prevClip.xy / max(prevClip.w, 1e-5)) * 0.5 + 0.5;

  if (prevClip.w <= 0.0 || any(lessThan(prevUv, vec2(0.001))) || any(greaterThan(prevUv, vec2(0.999)))) {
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
