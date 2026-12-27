//! Clouds of the convection model (`seamoon_core::convection`): the box of air is laid side by side over the land.

use crate::shaders::{ATMO_COMMON_GLSL, FRAME_UBO_GLSL, PERIODIC_NOISE_GLSL};
use seamoon_core::convection::{DX, DZ, FIRST, N, SHOWN, SPAN};

/// Surplus of water in the air, and what the eye and the sun meet of it.
fn air_glsl() -> String {
    format!(
        "uniform highp sampler3D uCloudAir; // surplus of water: the state before and the one to come\n\
         uniform highp sampler3D uCloudGrain; // billows, coarse and fine\n\
         uniform highp sampler2D uCloudWet; // `airWeather` over the land around the eye\n\
         const float AIR_KM = {:?};\nconst float AIR_LOW = {:?};\nconst float AIR_TALL = {:?};\nconst float AIR_SPAN = {:?};\n{}",
        N as f64 * DX * 0.001,
        FIRST as f64 * DZ * 0.001,
        SHOWN as f64 * DZ * 0.001,
        SPAN,
        r#"
const float CLOUD_LOW = 1.40;
const float CLOUD_TOP = 4.90;
const float WET_KM = 262.0;
// Every pattern repeats within the box, so that nothing jumps where the box begins anew
const float BEND_KM = AIR_KM / 9.0;
const float GRAIN_KM = AIR_KM / 3.0;
const float FINE_KM = AIR_KM / 21.0;

vec2 airPlace(vec3 pKm) { return vec2(dot(pKm, uAirX.xyz) + uAirX.w, dot(pKm, uAirZ.xyz) + uAirZ.w); }

// More or less water in the air at `m`, km from the eye along the axes of the box
float airWet(vec2 m) { return textureLod(uCloudWet, m / (2.0 * WET_KM) + 0.5, 0.0).r * 2.0 - 1.0 + uAirInfo.y; }

// Surplus in g/kg at `at` = place on the box and height above the sea, km
float airSurplus(vec3 at, float lod) {
  vec2 v = textureLod(uCloudAir, vec3(at.xy / AIR_KM, (at.z - AIR_LOW) / AIR_TALL), lod).rg;
  return (mix(v.x, v.y, uAirInfo.x) * 2.0 - 1.0) * AIR_SPAN;
}

// Extinction per km. Cloud water scatters some 60 per km for every g/kg
float airThick(float s, float h) {
  return clamp(s * 60.0, 0.0, 45.0) * smoothstep(CLOUD_LOW, CLOUD_LOW + 0.10, h);
}
"#
    )
}

/// More water where great weather systems lie (the same that are seen from orbit). Drawn over the land around the eye, so
/// that every place has its own amount, whichever way it is looked at.
pub fn cloud_wet_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nin vec2 vUv;\nlayout(location = 0) out vec4 oCol;\n{FRAME_UBO_GLSL}\n{ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{}",
        r#"
void main() {
  vec2 m = (vUv * 2.0 - 1.0) * 262.0;
  vec3 up = normalize(uPlanetUpTime.xyz * sqrt(ATMO_RE * ATMO_RE - dot(m, m)) + uAirX.xyz * m.x + uAirZ.xyz * m.y);
  vec3 p, swept;
  float low = weatherSystems(up, uPlanetUpTime.w, p, swept);
  oCol = vec4(weatherWater(low, p) * 0.5 + 0.5, 0.0, 0.0, 1.0);
}
"#
    )
}

/// The clouds as the sun sees them, on the level of their bases around the eye: light that comes through, and what an
/// eye below would see of them.
pub fn cloud_map_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\nin vec2 vUv;\nlayout(location = 0) out vec4 oCol;\n{FRAME_UBO_GLSL}\n{ATMO_COMMON_GLSL}\n{}\n{}",
        air_glsl(),
        r#"
void main() {
  vec3 up = uPlanetUpTime.xyz, sun = uSunDirInt.xyz;
  vec2 m = (vUv * 2.0 - 1.0) * CLOUD_MAP_KM;
  vec3 base = up * (ATMO_RE + CLOUD_MAP_H) + uAirX.xyz * m.x + uAirZ.xyz * m.y;
  float w = airWet(m);
  vec2 at = airPlace(base);
  float mu = max(dot(up, sun), 0.12);
  vec2 lean = vec2(dot(sun, uAirX.xyz), dot(sun, uAirZ.xyz)) / mu;
  float dz = (CLOUD_TOP - CLOUD_MAP_H) / 14.0, beam = 0.0, above = 0.0;
  for (int i = 0; i < 14; i++) {
    float h = CLOUD_MAP_H + (float(i) + 0.5) * dz;
    beam += airThick(airSurplus(vec3(at + lean * (h - CLOUD_MAP_H), h), 0.5) + w - 0.10, h);
    above += airThick(airSurplus(vec3(at, h), 0.5) + w - 0.10, h);
  }
  // Thick clouds still let a good part of the light seep through
  float tau = beam * dz / mu;
  oCol = vec4(mix(exp(-tau * 0.35), 1.0 / (1.0 + 0.16 * tau), 0.45), 1.0 - exp(-above * dz * 0.35), 0.0, 1.0);
}
"#
    )
}

pub fn cloud_march_fs(taps: &str) -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uDepthTex;\nuniform sampler2D uTransmittanceLut;\nuniform sampler2D uMultiScatterLut;\nuniform sampler2D uAerialTex;\n\
         uniform vec4 uMarch; // steps, frame, fine billows, unused\n\
         in vec2 vUv;\nlayout(location = 0) out vec4 oCol;\nlayout(location = 1) out vec4 oFar;\n\
         {ATMO_COMMON_GLSL}\n{PERIODIC_NOISE_GLSL}\n{}\n{}\n{}",
        air_glsl(),
        crate::shaders::CLOUD_VIEW_GLSL,
        r#"
vec3 aerial(float slice, float row) {
  vec2 uv = (vec2(slice * 64.0, row * 48.0) + 0.5 + vUv * vec2(63.0, 47.0)) / vec2(1024.0, 96.0);
  return textureLod(uAerialTex, uv, 0.0).rgb;
}

// Light of a cloud `dist` km away after the air between
vec3 through(vec3 light, float alpha, float dist) {
  float z = 16.0 * pow(clamp(dist / 500.0, 0.0, 1.0), 1.0 / 3.0) - 1.0;
  vec3 veil, thru;
  if (z < 0.0) {
    float f = (z + 1.0) * (z + 1.0) * (z + 1.0);
    veil = aerial(0.0, 0.0) * f;
    thru = mix(vec3(1.0), aerial(0.0, 1.0), f);
  } else {
    float k = min(floor(z), 14.0);
    veil = mix(aerial(k, 0.0), aerial(k + 1.0, 0.0), z - k);
    thru = mix(aerial(k, 1.0), aerial(k + 1.0, 1.0), z - k);
  }
  return light * thru + veil * alpha;
}

// Turned by whole numbers, so that the patterns still repeat within the box, but not in line with it
const float FINE_MEAN = 0.551;
const mat3 GRAIN_TURN = mat3(3.0, -4.0, 0.0, 4.0, 3.0, 0.0, 0.0, 0.0, 5.0);
const mat3 OTHER_TURN = mat3(2.0, 3.0, 0.0, -3.0, 2.0, 0.0, 0.0, 0.0, 4.0);
const mat3 FINE_TURN = mat3(1.0, 2.0, 2.0, 2.0, 1.0, -2.0, 2.0, -2.0, 1.0);

// The box is bent a little, so that its cells do not show. How it is bent must not change with time: whole clouds would writhe
vec3 bent(vec3 at) {
  vec2 b = textureLod(uCloudGrain, vec3(at.y, at.z * 1.1, at.x) / BEND_KM, 0.0).rg - 0.5;
  return at + vec3(b * 0.9, b.x * 0.35 * smoothstep(CLOUD_LOW, CLOUD_LOW + 0.55, at.z));
}

// Adds the billows that the box is too coarse for to a surplus of `s`. `off` is what bending has moved
float billows(float s, vec3 at, vec3 off, float w, float lod, float fine) {
  vec3 q = vec3(at.xy, at.z * 1.1 - uAirInfo.z);
  float calm = smoothstep(CLOUD_LOW, CLOUD_LOW + 0.55, at.z);
  // Billows belong to rising air; the clear air between has none
  float live = smoothstep(-0.55, 0.25, s);
  float g = textureLod(uCloudGrain, GRAIN_TURN * (q + vec3(off.xy * 1.6, 0.0)) / GRAIN_KM, lod).r;
  // A closed cover shows how the billows repeat every few km: there others are laid over them, turned another way.
  // Where it is closed depends on the place alone, so that no cloud changes with the eye
  float closed = smoothstep(0.15, 0.55, w - uAirInfo.y);
  if (closed > 0.0) {
    float o = textureLod(uCloudGrain, OTHER_TURN * (q + vec3(off.yx * 1.6, 0.0)) / GRAIN_KM, lod).r;
    g = mix(g, 0.70 + (g + o - 1.40) * 0.71, closed);
  }
  s += (g - 0.70) * mix(0.8, 2.3, calm) * live;
  // Where they are too small to be seen their mean takes their place: clouds must not swell with distance
  if (s > -0.4) {
    g = fine > 0.0 ? mix(FINE_MEAN, textureLod(uCloudGrain, FINE_TURN * q / FINE_KM, 0.0).g, fine) : FINE_MEAN;
    s += (g - 0.62) * 0.95 * live * mix(0.4, 1.0, calm);
  }
  return s;
}
float billowed(vec3 at, vec3 off, float w, float lod, float fine) { return billows(airSurplus(at + off, 0.0) + w, at, off, w, lod, fine); }

@TAPS@
void main() {
  float camAltKm = uCamPosAlt.w;
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(uCamFwdFov.xyz + uCamRightAspect.xyz * (ndc.x * uCamFwdFov.w * uCamRightAspect.w) + uCamUpPad.xyz * (ndc.y * uCamFwdFov.w));
  bool isSky;
  float tScene = readDistKm(vUv, rd, isSky);
  vec3 camUp = uPlanetUpTime.xyz, sunDir = uSunDirInt.xyz;
  vec3 ro = camUp * (ATMO_RE + max(camAltKm, 0.005));
  float sunInt = uSunDirInt.w, sunH = dot(camUp, sunDir), cosT = dot(rd, sunDir);

  vec3 sun = sampleTransmittance(uTransmittanceLut, ATMO_RE + 2.8, sunH) * sunInt * 0.135 * smoothstep(-0.075, 0.0, sunH);
  vec3 sky = sampleMultiScatter(uMultiScatterLut, ATMO_RE + 2.8, sunH) * sunInt * 0.50 + NIGHT_AMB * smoothstep(0.05, -0.12, sunH) * 1.6;
  vec3 ground = (sky + sun * max(sunH, 0.0)) * vec3(0.16, 0.18, 0.17)
              + mix(vec3(0.020, 0.040, 0.075), vec3(0.060, 0.018, 0.070), 0.5) * uCity.x * smoothstep(0.10, -0.08, sunH);

  float altFade = 1.0 - smoothstep(65.0, 108.0, camAltKm);
  float tCirrus;
  vec4 cirrus = evalCirrusLayer(ro, rd, tScene, sunDir, camUp, uPlanetUpTime.w, sun * 1.04, sky * 0.88, cloudPhase3(cosT), tCirrus);
  cirrus.rgb = through(cirrus.rgb, cirrus.a, tCirrus);

  vec2 top = atmoRaySphere(ro, rd, ATMO_RE + CLOUD_TOP), low = atmoRaySphere(ro, rd, ATMO_RE + CLOUD_LOW);
  float t0 = -1.0, t1 = -1.0;
  if (top.y > 0.0) {
    if (camAltKm < CLOUD_LOW) { t0 = max(low.y, 0.0); t1 = top.y; }
    else if (camAltKm <= CLOUD_TOP) { t0 = 0.0; t1 = low.x > 0.0 ? min(low.x, top.y) : top.y; }
    else { t0 = max(top.x, 0.0); t1 = low.x > 0.0 ? low.x : top.y; }
    t1 = min(t1, min(tScene, 150.0 + camAltKm));
  }
  vec3 light = vec3(0.0);
  float trans = 1.0, far = 0.0, weight = 0.0;
  if (t1 > t0) {
    float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + uMarch.y * 0.61803399);
    // Along the ray the box coordinates run straight; only the height bends
    vec2 at0 = airPlace(ro), dir = vec2(dot(rd, uAirX.xyz), dot(rd, uAirZ.xyz));
    vec3 lean = vec3(dot(sunDir, uAirX.xyz), dot(sunDir, uAirZ.xyz), 0.0);
    float t = t0, rnd = jit;
    float grow = 1.0 / uMarch.x, since = 1.0, spent = 0.0;
    vec3 S = vec3(0.0);
    t += jit * max(0.05, t0 * 0.012);
    for (int i = 0; i < 360; i++) {
      if (spent >= uMarch.x || t > t1 || trans < 0.015) break;
      vec3 p = ro + rd * t;
      float r = length(p), h = r - ATMO_RE;
      vec3 at = vec3(at0 + dir * t, h);
      float fine = uMarch.z * (1.0 - smoothstep(14.0, 44.0, t));
      float unit = max(0.050, t * 0.0095) * 90.0 * grow;
      float w = airWet(dir * t);
      vec3 off = bent(at) - at;
      float s = airSurplus(at + off, 0.0) + w;
      // Strides through clear air are short enough not to leap over a bulge or a shred, and of uneven length: what they
      // miss would otherwise be missed in every frame alike, and come and go as the eye moves
      rnd = fract(rnd + 0.61803399);
      float uneven = 0.6 + 0.8 * rnd, away = smoothstep(10.0, 30.0, t);
      // Too dry for billows. A look at clear air costs little, and must not use up
      // the steps for clouds behind it
      if (s < -0.34) { t += max(unit, min((-s - 0.24) * mix(0.7, 1.2, away), max(1.0, t * 0.025))) * uneven; spent += 0.15; continue; }
      spent += 1.0;
      s = billows(s, at, off, w, min(t * 0.02, 1.6), fine);
      float ext = airThick(s, h);
      if (ext <= 0.0) { t += max(unit * 0.9, min(-s * mix(0.25, 0.45, away), 0.25)) * uneven; spent -= 0.7; continue; }
      float dt = unit * mix(1.5, 0.8, trans);
      lean.z = dot(p / r, sunDir);
      // The eye takes sunlit clouds for brighter than they are
      float stepT = exp(-ext * dt);
      // Light changes slowly along the ray: worked out anew once enough of the picture has gathered
      since += trans * (1.0 - stepT);
      if (since > 0.10) {
        S = 1.55 * cloudLight(at, off, w, ext, lean, h, cosT, sun, sky, ground);
        since = 0.0;
      }
      light += trans * (1.0 - stepT) * S;
      far += trans * (1.0 - stepT) * t;
      weight += trans * (1.0 - stepT);
      trans *= stepT;
      t += dt;
    }
  }
  float dist = weight > 1e-4 ? far / weight : cirrus.a > 0.0 ? tCirrus : max(t0, 0.0) + 4.0;
  float alpha = 1.0 - trans;
  if (alpha > 1e-3) {
    light = through(light, alpha, dist);
  }
  float keep = cloudsKept(dist, camAltKm);
  light *= keep;
  alpha *= keep;
  oCol = vec4(light + (1.0 - alpha) * cirrus.rgb * altFade, clamp(alpha + (1.0 - alpha) * cirrus.a * altFade, 0.0, 1.0));
  oFar = vec4(dist, 0.0, 0.0, 1.0);
}
"#
    ).replace("@TAPS@", taps)
}

/// Light that a point of a cloud sends to the eye, by summing ever softer rounds of scattering (after Wrenninge et al. 2013).
/// The numbers are fitted to `examples/cloud_light.rs`, which follows the light the exact way.
pub const LIGHT_ROUNDS_GLSL: &str = r#"
vec3 cloudLight(vec3 at, vec3 off, float w, float ext, vec3 lean, float h, float cosT, vec3 sun, vec3 sky, vec3 ground) {
  float tau = airThick(billowed(at + lean * 0.08, off, w, 0.5, 0.0), h + lean.z * 0.08) * 0.08;
  tau += airThick(billowed(at + lean * 0.20, off, w, 1.0, 0.0), h + lean.z * 0.20) * 0.16;
  at += off;
  w -= 0.12;
  tau += airThick(airSurplus(at + lean * 0.46, 0.5) + w, h + lean.z * 0.46) * 0.53;
  tau += airThick(airSurplus(at + lean * 1.05, 1.5) + w, h + lean.z * 1.05) * 9.4;
  float a = 1.0, b = 1.0, c = 1.0, sum = 0.0;
  for (int i = 0; i < 5; i++) {
    sum += a * mix(hgLobe(cosT, -0.25 * c), hgLobe(cosT, 0.82 * c), 0.78) * exp(-tau * b);
    a *= 0.697; b *= 0.161; c *= 0.0232;
  }
  float over = airThick(airSurplus(at + vec3(0.0, 0.0, 0.45), 1.6) + w, h + 0.45);
  float open = 0.345 / (1.0 + 0.586 * over);
  float low = 1.0 - smoothstep(CLOUD_LOW, CLOUD_LOW + 2.37, h);
  return sun * (sum * 0.566 * 3.14159) + sky * (0.278 + 0.722 * open) + ground * (0.072 + 0.572 * low);
}
"#;

/// The same light from a small neural network that has learnt it from the exact way. The idea is Charles Grassi's
/// ("Neural Shaders, Explained With Clouds"); the measures, the code and the weights are our own.
pub fn light_net_glsl() -> String {
    const IN: usize = 13;
    const H: usize = 16;
    let w = &seamoon_core::cloud_net::NET;
    // Four rows of weights at a time, four columns to a matrix
    let layer = |out: &str, from: &str, first: usize, rows: usize, cols: usize| -> String {
        (0..rows.div_ceil(4))
            .map(|r| {
                let at = |i: usize, j: usize| if r * 4 + i < rows && j < cols { w[first + (r * 4 + i) * (cols + 1) + j] } else { 0.0 };
                let four = |j: usize| (0..4).map(|i| format!("{:?}", at(i, j))).collect::<Vec<_>>().join(",");
                let base = (0..4).map(|i| if r * 4 + i < rows { format!("{:?}", w[first + (r * 4 + i) * (cols + 1) + cols]) } else { "0.0".into() }).collect::<Vec<_>>().join(",");
                let sum: String = (0..cols.div_ceil(4)).map(|c| format!("+mat4({},{},{},{})*{from}{c}", four(c * 4), four(c * 4 + 1), four(c * 4 + 2), four(c * 4 + 3))).collect();
                format!("  vec4 {out}{r} = vec4({base}){sum};\n")
            })
            .collect()
    };
    let relu = |v: &str| -> String { (0..H / 4).map(|i| format!("  {v}{i} = max({v}{i}, 0.0);\n")).collect() };
    let two = (IN + 1) * H;
    let three = two + (H + 1) * H;
    format!(
        "vec3 cloudLight(vec3 at, vec3 off, float w, float ext, vec3 lean, float h, float cosT, vec3 sun, vec3 sky, vec3 ground) {{\n\
         float s1 = airThick(billowed(at + lean * 0.08, off, w, 0.5, 0.0), h + lean.z * 0.08);\n\
         float s2 = airThick(billowed(at + lean * 0.20, off, w, 1.0, 0.0), h + lean.z * 0.20);\n\
         at += off; w -= 0.12;\n\
         vec3 up = vec3(0.0, 0.0, 0.45);\n\
         vec4 x0 = vec4(ext, airThick(airSurplus(at, 0.6) + w, h), airThick(airSurplus(at, 1.6) + w, h), airThick(airSurplus(at, 2.6) + w, h)) / 45.0;\n\
         vec4 x1 = vec4(airThick(airSurplus(at + up, 1.6) + w, h + 0.45), airThick(airSurplus(at - up, 1.6) + w, h - 0.45), s1, s2) / 45.0;\n\
         vec4 x2 = vec4(airThick(airSurplus(at + lean * 0.46, 0.5) + w, h + lean.z * 0.46) / 45.0, airThick(airSurplus(at + lean * 1.05, 1.5) + w, h + lean.z * 1.05) / 45.0, cosT, (h - CLOUD_LOW) / 2.0);\n\
         vec4 x3 = vec4(lean.z, 0.0, 0.0, 0.0);\n{}{}{}{}{}\
         vec3 l = clamp(exp(o0.xyz) - vec3(0.01, 0.1, 0.1), 0.0, 1.5);\n\
         return sun * (l.x * 3.14159) + sky * l.y + ground * l.z;\n}}\n",
        layer("a", "x", 0, H, IN), relu("a"), layer("b", "a", two, H, H), relu("b"), layer("o", "b", three, 3, H),
    )
}

/// Joins the noisy picture of this frame with those before.
pub fn cloud_blend_fs() -> String {
    format!(
        "#version 300 es\nprecision highp float;\n{FRAME_UBO_GLSL}\n\
         uniform sampler2D uNew;\nuniform sampler2D uFar;\nuniform sampler2D uOld;\nuniform mat4 uPrevViewProj;\nuniform vec3 uDeltaOrigin;\nuniform float uFresh;\n\
         in vec2 vUv;\nout vec4 oCol;\n{}",
        r#"
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy), size = textureSize(uNew, 0) - 1;
  vec4 now = texelFetch(uNew, px, 0), lo = now, hi = now, m1 = vec4(0.0), m2 = vec4(0.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec4 s = texelFetch(uNew, clamp(px + ivec2(x, y), ivec2(0), size), 0);
    lo = min(lo, s); hi = max(hi, s); m1 += s; m2 += s * s;
  }
  m1 /= 9.0;
  vec4 dev = sqrt(max(m2 / 9.0 - m1 * m1, vec4(0.0)));
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(uCamFwdFov.xyz + uCamRightAspect.xyz * (ndc.x * uCamFwdFov.w * uCamRightAspect.w) + uCamUpPad.xyz * (ndc.y * uCamFwdFov.w));
  vec4 q = uPrevViewProj * vec4(uCamPosAlt.xyz + rd * texelFetch(uFar, px, 0).r * 1000.0 + uDeltaOrigin, 1.0);
  vec2 was = q.xy / max(q.w, 1e-5) * 0.5 + 0.5;
  if (uFresh > 0.5 || q.w <= 0.0 || any(lessThan(was, vec2(0.0))) || any(greaterThan(was, vec2(1.0)))) {
    oCol = mix(now, m1, 0.6);
    return;
  }
  vec4 old = clamp(textureLod(uOld, was, 0.0), min(lo, m1 - dev * 1.6), max(hi, m1 + dev * 1.6));
  oCol = mix(old, now, 0.09);
}
"#
    )
}
