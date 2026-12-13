import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL, AtmosphereLUTs } from './atmosphereLut';
import { CloudTextures } from './cloudTextures';

/**
 * AAA Unified Depth-Aware Volumetric Cloud Engine (Nubis / MSFS / Horizon style).
 *
 * Key upgrades:
 *  - True Schneider Perlin-Worley density carving (crisp puffy cumulus towers & clear blue gaps,
 *    never uniform gray overcast fog!)
 *  - 64-step adaptive empty-space-skipping raymarch + IGN spatio-temporal jitter
 *  - 3-octave Wrenninge/Schneider multi-scattering + dual-lobe HG silver lining
 *  - Warm golden sunlit tops, atmospheric-blue shadowed bellies, and ground bounce fill
 *  - Crisp Blue Marble synoptic swirling cloud decks & glowing sunset terminator from orbit
 *  - Exact Reversed-Z DepthTexture occlusion (mountains pierce naturally through cloud decks)
 */

export const CLOUD_BOTTOM = 1350; // meters above sea level
export const CLOUD_TOP = 9200;    // meters above sea level (anvil & cirrus top)

export const CLOUD_BOTTOM_KM = CLOUD_BOTTOM * 0.001;
export const CLOUD_TOP_KM = CLOUD_TOP * 0.001;

/**
 * Ultra-fast 1-tap Weather Map cloud shadow GLSL for terrain, sea, and vegetation.
 */
export const cloudShadowMapGLSL = /* glsl */ `
vec2 cloudDirToWeatherUv(vec3 dir, float windU) {
  float lon = atan(dir.z, dir.x);
  float lat = asin(clamp(dir.y, -1.0, 1.0));
  return vec2(fract(lon / 6.28318530718 + 0.5 + windU), clamp(lat / 3.14159265359 + 0.5, 0.002, 0.998));
}

float evalCloudShadowMap(
  sampler2D weatherMap,
  vec3 fragWorldRel,
  vec3 camPosRel,
  vec3 camUp,
  float camAltKm,
  vec3 sunDir,
  float cloudTime,
  float cloudCover
) {
  vec3 roKm = camUp * (${ATMO_PLANET_R_KM.toFixed(1)} + camAltKm) + (fragWorldRel - camPosRel) * 0.001;
  float rMid = ${ATMO_PLANET_R_KM.toFixed(1)} + 2.6;
  float tMid = -dot(roKm, sunDir);
  vec3 q = roKm + sunDir * tMid;
  float qLen = length(q);
  float diff = rMid - qLen;
  if (diff <= 0.0) return 1.0;
  float halfChord = sqrt(diff * (rMid + qLen));
  float tHit = (tMid - halfChord) > 0.0 ? (tMid - halfChord) : (tMid + halfChord);
  if (tHit <= 0.0) return 1.0;
  vec3 pHit = roKm + sunDir * tHit;
  float windU = cloudTime * 2.2e-6;
  vec2 uv = cloudDirToWeatherUv(normalize(pHit), windU);
  vec4 w = texture2D(weatherMap, uv);
  float covScale = clamp(cloudCover * 1.45, 0.12, 1.35);
  float cov = clamp((w.r - (1.0 - covScale)) / max(covScale, 0.10), 0.0, 1.0);
  float shadowAmt = smoothstep(0.18, 0.85, cov) * (0.44 + 0.30 * w.g);
  return 1.0 - clamp(shadowAmt, 0.0, 0.72);
}
`;

export interface CloudUniforms {
  uCover: { value: number };
  uTime: { value: number };
  uEnabled: { value: number };
}

export function makeCloudUniforms(): CloudUniforms {
  return {
    uCover: { value: 0.52 },
    uTime: { value: 0 },
    uEnabled: { value: 1 },
  };
}

const CLOUD_VS = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const CLOUD_FS = /* glsl */ `
  precision highp float;
  precision highp sampler3D;

  varying vec2 vUv;

  uniform sampler3D uShapeTex;
  uniform sampler3D uDetailTex;
  uniform sampler2D uWeatherMap;
  uniform sampler2D uDepthTex;
  uniform sampler2D uPrevCloudTex;
  uniform sampler2D uTransmittanceLut;
  uniform sampler2D uMultiScatterLut;
  uniform sampler2D uSkyViewLut;

  uniform vec3 uCamUp;
  uniform float uCamAltKm;
  uniform vec3 uCamFwd;
  uniform vec3 uCamRight;
  uniform vec3 uCamUpVec;
  uniform float uTanHalfFov;
  uniform float uAspect;
  uniform float uNear;
  uniform float uFar;
  uniform float uReversedZ;

  uniform vec3 uPrevFwd;
  uniform vec3 uPrevRight;
  uniform vec3 uPrevUpVec;
  uniform float uPrevTanHalfFov;
  uniform float uPrevAspect;
  uniform vec3 uCamDeltaKm;
  uniform float uHistoryWeight;
  uniform float uFrameIdx;
  uniform vec2 uResolution;

  uniform vec3 uSunDir;
  uniform float uSunIntensity;
  uniform float uTime;
  uniform float uCover;
  uniform float uEnabled;
  uniform float uMobile;

  ${atmosphereCommonGLSL}

  const float C_BOT_KM = ${CLOUD_BOTTOM_KM.toFixed(2)};
  const float C_TOP_KM = ${CLOUD_TOP_KM.toFixed(2)};
  const float C_THICK_KM = ${(CLOUD_TOP_KM - CLOUD_BOTTOM_KM).toFixed(2)};
  const float C_R_BOT = ATMO_RE + C_BOT_KM;
  const float C_R_TOP = ATMO_RE + C_TOP_KM;

  float remap(float v, float lo0, float hi0, float lo1, float hi1) {
    return lo1 + (v - lo0) / max(hi0 - lo0, 1e-5) * (hi1 - lo1);
  }

  // Exact Reversed-Z linearization (matches rendererPipeline.ts)
  float readSceneDistKm(vec2 uv, vec3 rd) {
    float d = texture2D(uDepthTex, uv).r;
    bool isSky = (uReversedZ > 0.5) ? (d <= 1e-12) : (d >= 1.0 - 1e-7);
    if (isSky) return 1e9;
    float viewZ = (uReversedZ > 0.5)
      ? (uNear * uFar) / max(uNear + d * (uFar - uNear), 1e-7)
      : (uNear * uFar) / max(uFar - d * (uFar - uNear), 1e-7);
    float cosRay = max(dot(rd, uCamFwd), 1e-4);
    return (viewZ / cosRay) * 0.001;
  }

  vec2 dirToWeatherUv(vec3 dir, float windU) {
    float lon = atan(dir.z, dir.x);
    float lat = asin(clamp(dir.y, -1.0, 1.0));
    return vec2(fract(lon / 6.28318530718 + 0.5 + windU), clamp(lat / 3.14159265359 + 0.5, 0.002, 0.998));
  }

  // Sculpted cloud vertical profile: flat condensation bases + billowing cumulus tops
  float heightGradient(float hFrac, float cloudType) {
    float stratus = smoothstep(0.0, 0.05, hFrac) * (1.0 - smoothstep(0.16, 0.30, hFrac));
    float cumulus = smoothstep(0.0, 0.06, hFrac) * (1.0 - smoothstep(0.32, 0.58, hFrac));
    float anvil   = smoothstep(0.0, 0.06, hFrac) * (1.0 - smoothstep(0.68, 0.94, hFrac));
    float t1 = smoothstep(0.0, 0.5, cloudType);
    float t2 = smoothstep(0.5, 1.0, cloudType);
    return mix(mix(stratus, cumulus, t1), anvil, t2);
  }

  // Sample volumetric cloud density at planet-centered position pKm.
  // Designed for BOTH crisp sculpted cumulus near ground AND Blue Marble fronts from orbit.
  float sampleCloudDensity(vec3 pKm, float distKm, float spaceBlend, bool doDetail, out float outHFrac) {
    float r = length(pKm);
    float hKm = r - ATMO_RE;
    outHFrac = clamp((hKm - C_BOT_KM) / C_THICK_KM, 0.0, 1.0);
    if (hKm <= C_BOT_KM || hKm >= C_TOP_KM) return 0.0;

    vec3 dir = pKm / r;
    float windU = uTime * 2.2e-6;
    vec4 weather = texture2D(uWeatherMap, dirToWeatherUv(dir, windU));

    // Scale global coverage cleanly from uCover
    float covScale = clamp(uCover * 1.48, 0.10, 1.38);
    float coverage = clamp(remap(weather.r, 1.0 - covScale, 1.0, 0.0, 1.0), 0.0, 1.0);
    float cloudType = weather.g;
    float wetness = weather.b;

    // High-altitude wispy cirrus streams (near 7.8..9.1 km)
    float cirrusH = smoothstep(0.80, 0.88, outHFrac) * (1.0 - smoothstep(0.91, 0.99, outHFrac));
    float cirrusDens = 0.0;
    if (cirrusH > 0.001 && weather.a > 0.08) {
      vec3 cUvw = pKm * vec3(0.025, 0.09, 0.025) + vec3(uTime * 0.0005, 0.0, uTime * 0.00018);
      float cShape = texture(uShapeTex, cUvw).r;
      cirrusDens = smoothstep(0.46, 0.80, weather.a * cShape) * cirrusH * 0.24;
    }

    float hGrad = heightGradient(outHFrac, cloudType);
    if (coverage * hGrad <= 0.01) return cirrusDens;

    // From orbit (spaceBlend -> 1): crisp swirling NASA Blue Marble cyclones & filaments
    // (~42% coverage so emerald continents, ochre deserts, and deep sapphire oceans shine through!)
    if (spaceBlend > 0.80) {
      vec3 orbUvw1 = pKm * 0.0085 + vec3(uTime * 0.0002, 0.0, 0.0);
      vec3 orbUvw2 = pKm * 0.026  - vec3(0.0, uTime * 0.0001, uTime * 0.00015);
      float orbMod1 = texture(uShapeTex, orbUvw1).r;
      float orbMod2 = texture(uShapeTex, orbUvw2).g;
      float orbDetail = orbMod1 * 0.66 + orbMod2 * 0.34;
      float orbFront = smoothstep(0.41, 0.89, coverage * (0.55 + 0.74 * orbDetail));
      float dOrb = orbFront * hGrad * (0.76 + 0.48 * wetness);
      return max(dOrb, cirrusDens * 1.05);
    }

    // Anvil top widening for tall cumulonimbus
    float anvilSpread = smoothstep(0.58, 0.86, outHFrac) * smoothstep(0.62, 0.92, cloudType);
    float effCov = clamp(coverage + anvilSpread * 0.22, 0.0, 1.0);

    // 3D world-anchored cauliflower shape (tileable 128^3 volume, ~16 km cell period -> sculpted cumulus!)
    vec3 windKm = vec3(uTime * 0.010, 0.0, uTime * 0.0035);
    vec3 shear = vec3(0.65, 0.0, 0.25) * (outHFrac * 1.35);
    vec3 shapeUvw = (pKm + windKm + shear) * 0.062;
    vec4 s = texture(uShapeTex, shapeUvw);
    float lowFbm = s.g * 0.625 + s.b * 0.25 + s.a * 0.125;

    // True Nubis positive-floor carving: crystal-clear blue sky pockets between cumulus towers
    float baseCloud = clamp(remap(s.r, 1.0 - lowFbm * 0.84, 1.0, 0.0, 1.0), 0.0, 1.0);
    baseCloud *= hGrad;

    float d = clamp(remap(baseCloud, 1.0 - effCov * 0.90, 1.0, 0.0, 1.0), 0.0, 1.0);
    d *= smoothstep(0.04, 0.44, effCov);

    // High-frequency Worley cauliflower erosion (crisp billowy turrets even at 2 km close-up!)
    if (doDetail && d > 0.004 && distKm < 55.0) {
      float detFade = 1.0 - smoothstep(16.0, 55.0, distKm);
      vec3 detUvw = (pKm - windKm * 0.55) * 0.42;
      vec3 det = texture(uDetailTex, detUvw).rgb;
      float detFbm = det.r * 0.625 + det.g * 0.25 + det.b * 0.125;
      float detMod = mix(detFbm, 1.0 - detFbm, clamp(outHFrac * 1.9, 0.0, 1.0));
      // Extra close-range sharpness prevents soft cotton-ball blur when flying through cloud deck
      float closeCrisp = 1.0 - smoothstep(4.0, 20.0, distKm);
      d = clamp(remap(d, detMod * (0.50 + 0.18 * closeCrisp) * detFade, 1.0, 0.0, 1.0), 0.0, 1.0);
    }

    // Blend smoothly into orbital synoptic density between 50 km and 400 km altitude
    if (spaceBlend > 0.01) {
      vec3 orbUvw = pKm * 0.0085;
      float orbMod = texture(uShapeTex, orbUvw).r;
      float dOrb = smoothstep(0.36, 0.88, coverage * (0.58 + 0.72 * orbMod)) * hGrad;
      d = mix(d, dOrb, spaceBlend);
    }

    float density = d * (0.95 + 0.65 * wetness) * smoothstep(0.0, 0.06, outHFrac);
    return max(density, cirrusDens);
  }

  // Dual-lobe Henyey-Greenstein phase function (silver lining + soft backscatter)
  float cloudPhase(float cosTheta, float gFwd) {
    float p1 = atmoPhaseM(cosTheta, gFwd);
    float p2 = atmoPhaseM(cosTheta, -0.28);
    return mix(p1, p2, 0.25);
  }

  // Fast 3-step (2-step on mobile) cone light march toward the sun + Wrenninge multi-scattering
  vec2 lightMarch(vec3 pKm, float distKm, float spaceBlend, float cosTheta) {
    float od = 0.0;
    const float offsets[3] = float[3](0.28, 1.15, 3.20);
    const float weights[3] = float[3](0.55, 1.25, 2.38);
    int nL = (uMobile > 0.5) ? 2 : 3;
    float wScale = (uMobile > 0.5) ? 1.55 : 1.0;
    float hf;
    for (int i = 0; i < 3; i++) {
      if (i >= nL) break;
      vec3 ps = pKm + uSunDir * offsets[i];
      float d = sampleCloudDensity(ps, distKm, spaceBlend, false, hf);
      od += d * weights[i] * wScale;
    }

    float ph0 = cloudPhase(cosTheta, 0.78);
    float ph1 = cloudPhase(cosTheta, 0.38);
    float ph2 = 0.25 / ATMO_PI;

    float ms = exp(-od * 1.45) * ph0 * 2.4
             + exp(-od * 0.42) * ph1 * 1.45
             + exp(-od * 0.12) * ph2 * 1.65;

    float ao = exp(-od * 0.28);
    return vec2(ms, ao);
  }

  void main() {
    if (uEnabled < 0.5) {
      gl_FragColor = vec4(0.0);
      return;
    }

    vec2 ndc = vUv * 2.0 - 1.0;
    vec3 rd = normalize(
      uCamFwd
      + uCamRight * (ndc.x * uTanHalfFov * uAspect)
      + uCamUpVec * (ndc.y * uTanHalfFov)
    );

    vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm);
    float tSceneKm = readSceneDistKm(vUv, rd);

    vec2 tTop = atmoRaySphere(roKm, rd, C_R_TOP);
    if (tTop.y <= 0.0) {
      gl_FragColor = vec4(0.0);
      return;
    }
    vec2 tBot = atmoRaySphere(roKm, rd, C_R_BOT);

    float tStart = 0.0;
    float tEnd = 0.0;

    if (uCamAltKm < C_BOT_KM) {
      if (tBot.y <= 0.0) { gl_FragColor = vec4(0.0); return; }
      tStart = max(tBot.y, 0.0);
      tEnd = tTop.y;
    } else if (uCamAltKm > C_TOP_KM) {
      tStart = max(tTop.x, 0.0);
      tEnd = (tBot.x > 0.0) ? tBot.x : tTop.y;
    } else {
      tStart = 0.0;
      tEnd = (tBot.x > 0.0) ? tBot.x : tTop.y;
    }

    // Clip ray cleanly against scene terrain/mountains/ocean
    tEnd = min(tEnd, tSceneKm);

    float spaceBlend = smoothstep(50.0, 420.0, uCamAltKm);
    float maxSpan = mix(150.0, 38.0, smoothstep(0.0, 0.35, abs(dot(rd, uCamUp))));
    if (uCamAltKm > 60.0) maxSpan = 280.0;
    tEnd = min(tEnd, tStart + maxSpan);

    vec4 currOut = vec4(0.0);
    if (tEnd > tStart + 0.015) {
      int maxSteps = (uMobile > 0.5)
        ? int(mix(14.0, 10.0, spaceBlend))
        : int(mix(28.0, 20.0, spaceBlend));
      float span = tEnd - tStart;
      float baseDt = span / float(maxSteps);

      // Spatio-temporal Interleaved Gradient Noise jitter (gentler in orbit to kill limb dither)
      vec2 px = vUv * uResolution;
      float ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
      float jitter = fract(ign + mod(uFrameIdx, 16.0) * 0.61803398875) * mix(1.0, 0.25, spaceBlend);

      float cosTheta = dot(rd, uSunDir);
      vec3 accumLight = vec3(0.0);
      float trans = 1.0;
      float weightedT = 0.0;
      float weightSum = 0.0;

      // Rich sky ambient for shadowed cloud bellies (zenith + horizon tint from Sky-View LUT)
      float sunCosCam = dot(uCamUp, uSunDir);
      vec3 skyZenith = (uCamAltKm < 90.0)
        ? texture2D(uSkyViewLut, vec2(0.5, 0.94)).rgb
        : sampleMultiScatter(uMultiScatterLut, ATMO_RE + 4.0, sunCosCam) * uSunIntensity * 0.78;
      vec3 skyHorizon = (uCamAltKm < 90.0)
        ? texture2D(uSkyViewLut, vec2(0.5, 0.54)).rgb
        : skyZenith;
      vec3 skyAmbTop = max(skyZenith * 0.85 + skyHorizon * 0.25, vec3(0.005, 0.008, 0.016));
      vec3 skyAmbBot = max(skyZenith * 0.32 + vec3(0.06, 0.09, 0.14) * max(sunCosCam, 0.0), vec3(0.003, 0.005, 0.010));

      // Adaptive empty-space skipping raymarch (2.4x coarse stride in clear air, fine inside clouds)
      float t = tStart + baseDt * jitter;
      int emptyRun = 4;
      for (int i = 0; i < 36; i++) {
        if (t >= tEnd || trans < 0.025 || i >= maxSteps) break;
        float stepMult = (emptyRun >= 3 && spaceBlend < 0.5) ? 2.4 : 1.0;
        float dt = min(baseDt * stepMult, tEnd - t);

        vec3 p = roKm + rd * t;
        float hFrac;
        bool useFine = (uMobile < 0.5) && (stepMult < 1.1) && (spaceBlend < 0.5);
        float dens = sampleCloudDensity(p, t, spaceBlend, useFine, hFrac);

        if (dens > 0.003) {
          if (stepMult > 1.1) {
            t = max(tStart, t - baseDt * 1.20);
            emptyRun = 0;
            continue;
          }
          emptyRun = 0;

          float r = length(p);
          vec3 upP = p / r;
          float muSun = dot(upP, uSunDir);
          vec2 tSunG = atmoRaySphere(p, uSunDir, ATMO_RE - 0.15);
          float planetShadow = (tSunG.x > 0.0) ? 0.0 : 1.0;

          vec3 sunTrans = sampleTransmittance(uTransmittanceLut, r, muSun) * planetShadow;
          vec3 directSunCol = sunTrans * uSunIntensity * mix(0.25, 0.18, spaceBlend);

          vec2 lm;
          if (spaceBlend < 0.72) {
            lm = lightMarch(p, t, spaceBlend, cosTheta);
          } else {
            // Nuanced sunlit-to-shaded 3D orbital cloud brightness (prevents flat white clipping!)
            float orbLit = smoothstep(-0.08, 0.42, muSun);
            float heightLit = 0.72 + 0.28 * hFrac;
            lm = vec2(mix(0.26, 0.78, orbLit) * heightLit, 0.72);
          }

          float powder = mix(1.0, 1.0 - exp(-dens * 8.5), 0.26 * (1.0 - max(cosTheta, 0.0)));
          float dayScale = smoothstep(-0.14, 0.12, muSun);
          vec3 amb = mix(skyAmbBot, skyAmbTop, smoothstep(0.05, 0.78, hFrac))
                   * (0.35 + 0.65 * lm.y) * (0.04 + 0.96 * dayScale);
          vec3 groundBounce = vec3(0.11, 0.13, 0.12) * max(muSun, 0.0) * (1.0 - hFrac) * 0.35;

          // Flat darker condensation bases, bright sunlit billowing tops.
          float baseShade = mix(0.45, 1.0, smoothstep(0.0, 0.30, hFrac));
          float topGlow = 1.0 + 0.38 * smoothstep(0.50, 0.92, hFrac);
          // Luminous silver-lining forward scattering on thin rims near the sun.
          float silver = pow(max(cosTheta, 0.0), 5.0) * exp(-dens * 2.4)
                       * smoothstep(0.15, 0.75, hFrac) * (1.0 - smoothstep(0.85, 0.99, hFrac));

          vec3 scatterLight = directSunCol * lm.x * powder * 1.45 * baseShade * topGlow
                            + directSunCol * silver * 2.1
                            + amb + groundBounce;

          float sigmaT = dens * mix(2.55, 3.10, spaceBlend);
          float stepTrans = exp(-sigmaT * dt);
          vec3 integ = scatterLight * (1.0 - stepTrans);

          accumLight += trans * integ;
          float wT = trans * (1.0 - stepTrans);
          weightedT += t * wT;
          weightSum += wT;
          trans *= stepTrans;
        } else {
          emptyRun++;
        }
        t += dt;
      }

      float alpha = 1.0 - trans;
      if (alpha > 0.002) {
        float avgT = weightedT / max(weightSum, 1e-4);
        vec3 atmoT;
        vec3 atmoIn = integrateAtmosphere(
          uTransmittanceLut,
          uMultiScatterLut,
          roKm,
          rd,
          avgT,
          uSunDir,
          uSunIntensity,
          6,
          atmoT
        );
        accumLight = accumLight * atmoT + atmoIn * alpha;
      }
      currOut = vec4(max(accumLight, vec3(0.0)), clamp(alpha, 0.0, 1.0));
    }

    // ---- Temporal Reprojection (rebase-immune) ----
    if (uHistoryWeight > 0.001) {
      float reprojDist = clamp((tEnd > tStart) ? 0.5 * (tStart + tEnd) : 25.0, 2.0, 400.0);
      vec3 pRelPrev = rd * reprojDist + uCamDeltaKm;
      float pz = dot(pRelPrev, uPrevFwd);
      if (pz > 0.01) {
        float px = dot(pRelPrev, uPrevRight) / (pz * uPrevTanHalfFov * uPrevAspect);
        float py = dot(pRelPrev, uPrevUpVec) / (pz * uPrevTanHalfFov);
        vec2 prevUv = vec2(px, py) * 0.5 + 0.5;
        if (prevUv.x > 0.005 && prevUv.x < 0.995 && prevUv.y > 0.005 && prevUv.y < 0.995) {
          vec4 prev = texture2D(uPrevCloudTex, prevUv);
          float dR = readSceneDistKm(vUv + vec2(1.0 / uResolution.x, 0.0), rd);
          float dU = readSceneDistKm(vUv + vec2(0.0, 1.0 / uResolution.y), rd);
          float edgeDiff = max(abs(dR - tSceneKm), abs(dU - tSceneKm)) / max(tSceneKm, 1.0);
          float w = uHistoryWeight * (1.0 - smoothstep(0.04, 0.20, edgeDiff));
          currOut = mix(currOut, prev, w);
        }
      }
    }

    // Smooth fade-out over 200..320 km; above 320 km the pass is skipped and a
    // separate analytic orbital cloud shell takes over.
    currOut *= 1.0 - smoothstep(200.0, 320.0, uCamAltKm);

    gl_FragColor = currOut;
  }
`;

export class VolumetricCloudPass {
  readonly textures: CloudTextures;
  readonly uniforms: CloudUniforms;

  private rtA: THREE.WebGLRenderTarget;
  private rtB: THREE.WebGLRenderTarget;
  private ping = 0;
  private frameIdx = 0;
  private scale = 0.38;
  private lastFullW = 1;
  private lastFullH = 1;

  private readonly scene: THREE.Scene;
  private readonly cam: THREE.OrthographicCamera;
  private readonly mat: THREE.ShaderMaterial;

  private readonly prevAbsCam = new THREE.Vector3();
  private readonly prevFwd = new THREE.Vector3(0, 0, -1);
  private readonly prevRight = new THREE.Vector3(1, 0, 0);
  private readonly prevUp = new THREE.Vector3(0, 1, 0);
  private prevTanHalfFov = 0.577;
  private prevAspect = 1;
  private hasHistory = false;

  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _up = new THREE.Vector3();
  private readonly _delta = new THREE.Vector3();

  constructor(
    renderer: THREE.WebGLRenderer,
    atmoLuts: AtmosphereLUTs,
    width: number,
    height: number,
  ) {
    this.textures = new CloudTextures(renderer);
    this.uniforms = makeCloudUniforms();
    this.lastFullW = Math.max(1, width);
    this.lastFullH = Math.max(1, height);

    const hw = Math.max(1, Math.floor(this.lastFullW * this.scale));
    const hh = Math.max(1, Math.floor(this.lastFullH * this.scale));
    const rtOpts: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      depthBuffer: false,
      stencilBuffer: false,
    };
    this.rtA = new THREE.WebGLRenderTarget(hw, hh, rtOpts);
    this.rtB = new THREE.WebGLRenderTarget(hw, hh, rtOpts);

    this.scene = new THREE.Scene();
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        uShapeTex: { value: this.textures.shapeTex },
        uDetailTex: { value: this.textures.detailTex },
        uWeatherMap: { value: this.textures.weatherRT.texture },
        uDepthTex: { value: null },
        uPrevCloudTex: { value: this.rtB.texture },
        uTransmittanceLut: { value: atmoLuts.transmittanceRT.texture },
        uMultiScatterLut: { value: atmoLuts.multiScatterRT.texture },
        uSkyViewLut: { value: atmoLuts.skyViewRT.texture },

        uCamUp: { value: new THREE.Vector3(0, 1, 0) },
        uCamAltKm: { value: 1.0 },
        uCamFwd: { value: new THREE.Vector3(0, 0, -1) },
        uCamRight: { value: new THREE.Vector3(1, 0, 0) },
        uCamUpVec: { value: new THREE.Vector3(0, 1, 0) },
        uTanHalfFov: { value: 0.577 },
        uAspect: { value: 1.0 },
        uNear: { value: 1.0 },
        uFar: { value: 2e9 },
        uReversedZ: { value: 1.0 },

        uPrevFwd: { value: new THREE.Vector3(0, 0, -1) },
        uPrevRight: { value: new THREE.Vector3(1, 0, 0) },
        uPrevUpVec: { value: new THREE.Vector3(0, 1, 0) },
        uPrevTanHalfFov: { value: 0.577 },
        uPrevAspect: { value: 1.0 },
        uCamDeltaKm: { value: new THREE.Vector3() },
        uHistoryWeight: { value: 0.0 },
        uFrameIdx: { value: 0.0 },
        uResolution: { value: new THREE.Vector2(hw, hh) },

        uSunDir: { value: new THREE.Vector3(0.1, 0.35, 0.93).normalize() },
        uSunIntensity: { value: atmoLuts.sunIntensity },
        uTime: this.uniforms.uTime,
        uCover: this.uniforms.uCover,
        uEnabled: this.uniforms.uEnabled,
        uMobile: { value: 0.0 },
      },
      vertexShader: CLOUD_VS,
      fragmentShader: CLOUD_FS,
      depthTest: false,
      depthWrite: false,
    });

    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.mat);
    mesh.frustumCulled = false;
    this.scene.add(mesh);
  }

  get currentTexture(): THREE.Texture {
    return this.ping === 0 ? this.rtA.texture : this.rtB.texture;
  }

  get weatherTexture(): THREE.Texture {
    return this.textures.weatherRT.texture;
  }

  get resolution(): THREE.Vector2 {
    return this.mat.uniforms.uResolution.value;
  }

  setMobile(mobile: boolean): void {
    this.mat.uniforms.uMobile.value = mobile ? 1.0 : 0.0;
  }

  setScale(scale: number): void {
    const s = THREE.MathUtils.clamp(scale, 0.18, 0.65);
    if (Math.abs(s - this.scale) < 1e-3) return;
    this.scale = s;
    this.resize(this.lastFullW, this.lastFullH);
  }

  resize(width: number, height: number): void {
    this.lastFullW = Math.max(1, width);
    this.lastFullH = Math.max(1, height);
    const hw = Math.max(1, Math.floor(this.lastFullW * this.scale));
    const hh = Math.max(1, Math.floor(this.lastFullH * this.scale));
    this.rtA.setSize(hw, hh);
    this.rtB.setSize(hw, hh);
    this.mat.uniforms.uResolution.value.set(hw, hh);
    this.hasHistory = false;
  }

  render(
    renderer: THREE.WebGLRenderer,
    camera: THREE.PerspectiveCamera,
    absCam: THREE.Vector3,
    sunDir: THREE.Vector3,
    depthTexture: THREE.Texture,
    isReversedZ: boolean,
  ): THREE.Texture {
    const camR = absCam.length();
    const camAltKm = (camR - ATMO_PLANET_R_KM * 1000.0) * 0.001;
    // Skip volumetric cloud pass when disabled or in the high atmosphere /
    // space, where the analytic orbital cloud shell takes over (> 320 km).
    if (this.uniforms.uEnabled.value < 0.5 || camAltKm > 320.0) {
      return this.currentTexture;
    }
    const u = this.mat.uniforms;

    u.uDepthTex.value = depthTexture;
    u.uCamUp.value.copy(absCam).divideScalar(Math.max(camR, 1));
    u.uCamAltKm.value = camAltKm;

    camera.getWorldDirection(this._fwd);
    this._up.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
    this._right.crossVectors(this._fwd, this._up).normalize();
    this._up.crossVectors(this._right, this._fwd).normalize();

    const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5);
    u.uCamFwd.value.copy(this._fwd);
    u.uCamRight.value.copy(this._right);
    u.uCamUpVec.value.copy(this._up);
    u.uTanHalfFov.value = tanHalfFov;
    u.uAspect.value = camera.aspect;
    u.uNear.value = camera.near;
    u.uFar.value = camera.far;
    u.uReversedZ.value = isReversedZ ? 1.0 : 0.0;
    u.uSunDir.value.copy(sunDir);

    this._delta.copy(absCam).sub(this.prevAbsCam).multiplyScalar(0.001);
    const jumpKm = this._delta.length();
    const validHist = this.hasHistory && jumpKm < 25.0;

    u.uPrevFwd.value.copy(this.prevFwd);
    u.uPrevRight.value.copy(this.prevRight);
    u.uPrevUpVec.value.copy(this.prevUp);
    u.uPrevTanHalfFov.value = this.prevTanHalfFov;
    u.uPrevAspect.value = this.prevAspect;
    u.uCamDeltaKm.value.copy(this._delta);
    u.uHistoryWeight.value = validHist ? 0.72 : 0.0;
    u.uFrameIdx.value = this.frameIdx++;

    const dst = this.ping === 0 ? this.rtA : this.rtB;
    const src = this.ping === 0 ? this.rtB : this.rtA;
    u.uPrevCloudTex.value = src.texture;

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(dst);
    renderer.render(this.scene, this.cam);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;

    this.prevAbsCam.copy(absCam);
    this.prevFwd.copy(this._fwd);
    this.prevRight.copy(this._right);
    this.prevUp.copy(this._up);
    this.prevTanHalfFov = tanHalfFov;
    this.prevAspect = camera.aspect;
    this.hasHistory = true;

    const outTex = dst.texture;
    this.ping = 1 - this.ping;
    return outTex;
  }

  dispose(): void {
    this.rtA.dispose();
    this.rtB.dispose();
    this.textures.dispose();
    this.mat.dispose();
  }
}
