import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL, AtmosphereLUTs } from './atmosphereLut';
import { CloudTextures } from './cloudTextures';

/**
 * Unified Depth-Aware Volumetric Cloud Engine (Nubis / MSFS style).
 *
 * Replaces the legacy 2-hull (near/far) procedural noise shaders with:
 *  - Procedural 128^3 Perlin-Worley + 32^3 Detail Worley 3D textures (WebGL2)
 *  - Seamless spherical Global Weather Map (1024x512)
 *  - Single ground-to-space raymarch reading the opaque scene DepthTexture
 *    (mountains naturally pierce through cloud decks with zero pop/handoff)
 *  - Dual-lobe Henyey-Greenstein + Beer-Powder multi-scattering + 5-step cone light march
 *  - Physical sun/sky lighting & aerial perspective from AtmosphereLUTs
 *  - Half-resolution ping-pong Temporal Reprojection (rebase-immune)
 *  - 1-tap Weather Map cloud shadow snippet for terrain, sea, and vegetation
 */

export const CLOUD_BOTTOM = 1600; // meters above sea level
export const CLOUD_TOP = 11500;   // meters above sea level (anvil top)

export const CLOUD_BOTTOM_KM = CLOUD_BOTTOM * 0.001;
export const CLOUD_TOP_KM = CLOUD_TOP * 0.001;

/**
 * Ultra-fast 1-tap Weather Map cloud shadow GLSL for terrain, sea, and vegetation.
 * Expects uniforms: uWeatherMap (sampler2D), uSunDir, uCloudTime, uCloudCover,
 * uCloudShadow, uCamUp, uCamAltKm, uCamPos.
 */
export const cloudShadowMapGLSL = /* glsl */ `
vec2 cloudDirToWeatherUv(vec3 dir, float windU) {
  float lon = atan(dir.z, dir.x); // [-PI, PI]
  float lat = asin(clamp(dir.y, -1.0, 1.0)); // [-PI/2, PI/2]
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
  // Reconstruct fragment planet-centered position in km safely (no 6.37e6^2 cancellation)
  vec3 roKm = camUp * (${ATMO_PLANET_R_KM.toFixed(1)} + camAltKm) + (fragWorldRel - camPosRel) * 0.001;
  float rMid = ${ATMO_PLANET_R_KM.toFixed(1)} + 3.2;
  // Perpendicular sphere intersection along sunDir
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
  float cov = clamp((w.r - (1.0 - cloudCover * 1.45)) / max(cloudCover * 1.45, 0.08), 0.0, 1.0);
  // Soft shadow: denser under convective cumulonimbus towers (w.g)
  float shadowAmt = smoothstep(0.08, 0.85, cov) * (0.48 + 0.30 * w.g);
  return 1.0 - clamp(shadowAmt, 0.0, 0.78);
}
`;

export interface CloudUniforms {
  uCover: { value: number };
  uTime: { value: number };
  uEnabled: { value: number };
}

export function makeCloudUniforms(): CloudUniforms {
  return {
    uCover: { value: 0.48 },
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

  // Temporal reprojection (previous frame camera basis + delta in km)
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

  ${atmosphereCommonGLSL}

  const float C_BOT_KM = ${CLOUD_BOTTOM_KM.toFixed(2)};
  const float C_TOP_KM = ${CLOUD_TOP_KM.toFixed(2)};
  const float C_THICK_KM = ${(CLOUD_TOP_KM - CLOUD_BOTTOM_KM).toFixed(2)};
  const float C_R_BOT = ATMO_RE + C_BOT_KM;
  const float C_R_TOP = ATMO_RE + C_TOP_KM;

  float remap(float v, float lo0, float hi0, float lo1, float hi1) {
    return lo1 + (v - lo0) / max(hi0 - lo0, 1e-5) * (hi1 - lo1);
  }

  // Linearize scene depth (meters -> km along ray)
  float readSceneDistKm(vec2 uv, vec3 rd) {
    float d = texture2D(uDepthTex, uv).r;
    bool isSky = (uReversedZ > 0.5) ? (d <= 1e-7) : (d >= 1.0 - 1e-7);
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

  // Cloud vertical profile by cloud type (0 = stratus, 0.5 = cumulus, 1 = cumulonimbus anvil)
  float heightGradient(float hFrac, float cloudType) {
    float stratus = smoothstep(0.0, 0.06, hFrac) * (1.0 - smoothstep(0.14, 0.28, hFrac));
    float cumulus = smoothstep(0.0, 0.08, hFrac) * (1.0 - smoothstep(0.32, 0.58, hFrac));
    float anvil   = smoothstep(0.0, 0.07, hFrac) * (1.0 - smoothstep(0.76, 0.98, hFrac));
    // Slight anvil flare widen at top of tall towers
    float t1 = smoothstep(0.0, 0.5, cloudType);
    float t2 = smoothstep(0.5, 1.0, cloudType);
    return mix(mix(stratus, cumulus, t1), anvil, t2);
  }

  // Sample volumetric cloud density at planet-centered position pKm (with optional detail erosion)
  float sampleCloudDensity(vec3 pKm, float distKm, bool doDetail, out float outHFrac, out float outAnvil) {
    float r = length(pKm);
    float hKm = r - ATMO_RE;
    outHFrac = clamp((hKm - C_BOT_KM) / C_THICK_KM, 0.0, 1.0);
    outAnvil = 0.0;
    if (hKm <= C_BOT_KM || hKm >= C_TOP_KM) return 0.0;

    vec3 dir = pKm / r;
    float windU = uTime * 2.2e-6;
    vec4 weather = texture2D(uWeatherMap, dirToWeatherUv(dir, windU));

    // Global coverage scaling from uCover (keeps broken synoptic fronts & cumulus visible)
    float covBias = clamp(uCover * 1.65, 0.08, 1.5);
    float coverage = clamp(remap(weather.r, 1.0 - covBias, 1.0, 0.0, 1.0), 0.0, 1.0);
    float cloudType = weather.g;
    float wetness = weather.b;

    // High-altitude wispy cirrus near 10.0-11.2 km
    float cirrusH = smoothstep(0.82, 0.90, outHFrac) * (1.0 - smoothstep(0.92, 0.99, outHFrac));
    float cirrusDens = 0.0;
    if (cirrusH > 0.001 && weather.a > 0.05) {
      vec3 cUvw = pKm * vec3(0.022, 0.08, 0.022) + vec3(uTime * 0.0004, 0.0, uTime * 0.00015);
      float cShape = texture(uShapeTex, cUvw).r;
      cirrusDens = smoothstep(0.38, 0.78, weather.a * cShape) * cirrusH * 0.22;
    }

    float hGrad = heightGradient(outHFrac, cloudType);
    if (coverage * hGrad <= 0.004) return cirrusDens;

    // Anvil top widening for tall cumulonimbus
    float anvilSpread = smoothstep(0.62, 0.88, outHFrac) * smoothstep(0.60, 0.92, cloudType);
    outAnvil = anvilSpread;
    float effCov = clamp(coverage + anvilSpread * 0.25, 0.0, 1.0);

    // 3D world-anchored shape coordinate (tileable 128^3 volume, period ~24 km)
    vec3 windKm = vec3(uTime * 0.009, 0.0, uTime * 0.003);
    vec3 shear = vec3(0.7, 0.0, 0.3) * (outHFrac * 1.6);
    vec3 shapeUvw = (pKm + windKm + shear) * 0.042;
    vec4 s = texture(uShapeTex, shapeUvw);
    float lowFbm = s.g * 0.625 + s.b * 0.25 + s.a * 0.125;
    float baseCloud = remap(s.r, -(1.0 - lowFbm) * 0.65, 1.0, 0.0, 1.0);
    baseCloud = clamp(baseCloud * hGrad, 0.0, 1.0);

    // Threshold by weather coverage without squaring effCov away
    float d = clamp(remap(baseCloud, (1.0 - effCov) * 0.78, 1.0, 0.0, 1.0), 0.0, 1.0);
    d *= smoothstep(0.02, 0.35, effCov);

    // High-frequency Worley detail erosion for crisp cauliflower edges (near/mid only)
    if (doDetail && d > 0.005 && distKm < 120.0) {
      float detFade = 1.0 - smoothstep(45.0, 120.0, distKm);
      vec3 detUvw = (pKm - windKm * 0.6) * 0.24;
      vec3 det = texture(uDetailTex, detUvw).rgb;
      float detFbm = det.r * 0.625 + det.g * 0.25 + det.b * 0.125;
      float detMod = mix(detFbm, 1.0 - detFbm, clamp(outHFrac * 1.8, 0.0, 1.0));
      d = remap(d, detMod * 0.28 * detFade, 1.0, 0.0, 1.0);
      d = max(d, 0.0);
    }

    float density = d * (0.85 + 0.65 * wetness) * smoothstep(0.0, 0.04, outHFrac);
    return max(density, cirrusDens);
  }

  // Dual-lobe Henyey-Greenstein phase function (silver lining + soft backscatter)
  float cloudPhase(float cosTheta) {
    float g1 = 0.76;
    float g2 = -0.32;
    float p1 = atmoPhaseM(cosTheta, g1);
    float p2 = atmoPhaseM(cosTheta, g2);
    return mix(p1, p2, 0.28);
  }

  // 5-step cone light march toward the sun for realistic self-shadowing
  float lightMarch(vec3 pKm, float distKm) {
    float od = 0.0;
    const float offsets[5] = float[5](0.22, 0.62, 1.30, 2.40, 4.20);
    const float weights[5] = float[5](0.32, 0.48, 0.78, 1.15, 1.65);
    float hf, anv;
    for (int i = 0; i < 5; i++) {
      vec3 ps = pKm + uSunDir * offsets[i];
      float d = sampleCloudDensity(ps, distKm, i < 2, hf, anv);
      od += d * weights[i];
    }
    // 2-octave multi-scattering approximation (Schneider/Oz): prevents dark muddy cores
    float beer1 = exp(-od * 1.35);
    float beer2 = exp(-od * 0.32) * 0.52;
    return max(beer1, beer2);
  }

  void main() {
    if (uEnabled < 0.5) {
      gl_FragColor = vec4(0.0);
      return;
    }

    // Reconstruct world-space unit view ray from UV
    vec2 ndc = vUv * 2.0 - 1.0;
    vec3 rd = normalize(
      uCamFwd
      + uCamRight * (ndc.x * uTanHalfFov * uAspect)
      + uCamUpVec * (ndc.y * uTanHalfFov)
    );

    // Safe planet-centered camera origin in km
    vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm);

    // Exact scene terrain/sea/moon distance from Reversed-Z DepthTexture
    float tSceneKm = readSceneDistKm(vUv, rd);

    // Intersect cloud layer bounds [C_R_BOT, C_R_TOP]
    vec2 tTop = atmoRaySphere(roKm, rd, C_R_TOP);
    if (tTop.y <= 0.0) {
      gl_FragColor = vec4(0.0);
      return;
    }
    vec2 tBot = atmoRaySphere(roKm, rd, C_R_BOT);

    float tStart = 0.0;
    float tEnd = 0.0;

    if (uCamAltKm < C_BOT_KM) {
      // Below cloud deck: enter bottom sphere far hit, exit top sphere far hit
      if (tBot.y <= 0.0) { gl_FragColor = vec4(0.0); return; }
      tStart = max(tBot.y, 0.0);
      tEnd = tTop.y;
    } else if (uCamAltKm > C_TOP_KM) {
      // Above cloud deck (high altitude / orbit / space)
      tStart = max(tTop.x, 0.0);
      tEnd = (tBot.x > 0.0) ? tBot.x : tTop.y;
    } else {
      // Inside cloud layer [1.6 km .. 11.5 km]
      tStart = 0.0;
      tEnd = (tBot.x > 0.0) ? tBot.x : tTop.y;
    }

    // Clip ray against actual scene geometry (mountains naturally poke through clouds!)
    tEnd = min(tEnd, tSceneKm);

    // Cap maximum grazing march span so horizon rays stay crisp & fast
    float maxSpan = mix(160.0, 45.0, smoothstep(0.0, 0.35, abs(dot(rd, uCamUp))));
    if (uCamAltKm > 60.0) maxSpan = 350.0;
    tEnd = min(tEnd, tStart + maxSpan);

    vec4 currOut = vec4(0.0);
    if (tEnd > tStart + 0.02) {
      // Adaptive step count: 48 steps in/near atmosphere, scaling down to 18 from deep space
      float spaceBlend = smoothstep(50.0, 500.0, uCamAltKm);
      int steps = int(mix(48.0, 18.0, spaceBlend));
      float span = tEnd - tStart;
      float dt = span / float(steps);

      // Spatio-temporal Interleaved Gradient Noise jitter (eliminates step banding)
      vec2 px = vUv * uResolution;
      float ign = fract(52.9829189 * fract(0.06711056 * px.x + 0.00583715 * px.y));
      float jitter = fract(ign + mod(uFrameIdx, 16.0) * 0.61803398875);

      float cosTheta = dot(rd, uSunDir);
      // Blend isotropic multi-scattering floor with dual-lobe HG so sunlit clouds
      // gleam bright white at all viewing angles (including 90 deg and from space)
      // while keeping strong silver linings when looking toward the sun.
      float phase = mix(0.24, cloudPhase(cosTheta) * 2.6, 0.55);

      vec3 accumLight = vec3(0.0);
      float trans = 1.0;
      float weightedT = 0.0;
      float weightSum = 0.0;

      // Sky ambient reference color from Sky-View LUT / Multi-Scatter
      float sunCosCam = dot(uCamUp, uSunDir);
      vec3 skyAmbBase = (uCamAltKm < 100.0)
        ? texture2D(uSkyViewLut, skyDirToUv(uCamUp, uCamUp, uSunDir)).rgb * 0.55
        : sampleMultiScatter(uMultiScatterLut, ATMO_RE + 4.0, sunCosCam) * uSunIntensity * 0.8;
      // Floor night ambient gently (moonlight/starlight)
      vec3 skyAmb = max(skyAmbBase, vec3(0.004, 0.006, 0.012));

      float t = tStart + dt * jitter;
      for (int i = 0; i < 48; i++) {
        if (i >= steps || trans < 0.015) break;
        vec3 p = roKm + rd * t;
        float hFrac, anvil;
        float dens = sampleCloudDensity(p, t, spaceBlend < 0.5, hFrac, anvil);

        if (dens > 0.003) {
          float r = length(p);
          vec3 upP = p / r;
          float muSun = dot(upP, uSunDir);
          // Planet shadow check for sunset/night terminator
          vec2 tSunG = atmoRaySphere(p, uSunDir, ATMO_RE - 0.15);
          float planetShadow = (tSunG.x > 0.0) ? 0.0 : 1.0;

          // Physical sunlight color attenuated through Atmosphere Transmittance LUT!
          vec3 sunTrans = sampleTransmittance(uTransmittanceLut, r, muSun) * planetShadow;
          vec3 directSunCol = sunTrans * uSunIntensity * 0.26;

          // Self-shadowing light march + powder effect
          float lightEnergy = (spaceBlend < 0.7) ? lightMarch(p, t) : mix(0.55, 1.0, smoothstep(-0.1, 0.5, muSun));
          float powder = mix(1.0, 1.0 - exp(-dens * 7.5), 0.30 * (1.0 - max(cosTheta, 0.0)));

          // Height-modulated sky ambient (brighter tops, cooler shadowed bases)
          float dayAmbScale = smoothstep(-0.14, 0.12, muSun);
          vec3 amb = mix(skyAmb * 0.42, skyAmb * 1.15, smoothstep(0.0, 0.75, hFrac)) * (0.04 + 0.96 * dayAmbScale);
          amb += vec3(0.06, 0.08, 0.10) * max(muSun, 0.0) * (1.0 - hFrac) * 0.35;

          vec3 scatterLight = directSunCol * lightEnergy * phase * powder * 2.4 + amb;

          // Extinction integration (solid puffy cumulus & vivid satellite fronts)
          float sigmaT = dens * mix(2.2, 4.2, spaceBlend);
          float stepTrans = exp(-sigmaT * dt);
          vec3 integ = scatterLight * (1.0 - stepTrans);

          accumLight += trans * integ;
          float wT = trans * (1.0 - stepTrans);
          weightedT += t * wT;
          weightSum += wT;
          trans *= stepTrans;
        }
        t += dt;
      }

      float alpha = 1.0 - trans;
      if (alpha > 0.002) {
        float avgT = weightedT / max(weightSum, 1e-4);
        // Apply physical Atmosphere Aerial Perspective to distant clouds!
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
        // Premultiplied composition: cloud radiance attenuated by air + air inscatter weighted by cloud alpha
        accumLight = accumLight * atmoT + atmoIn * alpha;
      }
      currOut = vec4(max(accumLight, vec3(0.0)), clamp(alpha, 0.0, 1.0));
    }

    // ---- Temporal Reprojection (rebase-immune) ----
    if (uHistoryWeight > 0.001) {
      // Reproject a point along current ray at approximate cloud distance into previous frame
      float reprojDist = clamp((tEnd > tStart) ? 0.5 * (tStart + tEnd) : 25.0, 2.0, 400.0);
      vec3 pRelPrev = rd * reprojDist + uCamDeltaKm;
      float pz = dot(pRelPrev, uPrevFwd);
      if (pz > 0.01) {
        float px = dot(pRelPrev, uPrevRight) / (pz * uPrevTanHalfFov * uPrevAspect);
        float py = dot(pRelPrev, uPrevUpVec) / (pz * uPrevTanHalfFov);
        vec2 prevUv = vec2(px, py) * 0.5 + 0.5;
        if (prevUv.x > 0.005 && prevUv.x < 0.995 && prevUv.y > 0.005 && prevUv.y < 0.995) {
          vec4 prev = texture2D(uPrevCloudTex, prevUv);
          // Reduce history weight near sharp terrain-sky edges to prevent ghosting
          float dR = readSceneDistKm(vUv + vec2(1.0 / uResolution.x, 0.0), rd);
          float dU = readSceneDistKm(vUv + vec2(0.0, 1.0 / uResolution.y), rd);
          float edgeDiff = max(abs(dR - tSceneKm), abs(dU - tSceneKm)) / max(tSceneKm, 1.0);
          float w = uHistoryWeight * (1.0 - smoothstep(0.05, 0.25, edgeDiff));
          currOut = mix(currOut, prev, w);
        }
      }
    }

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

  private readonly scene: THREE.Scene;
  private readonly cam: THREE.OrthographicCamera;
  private readonly mat: THREE.ShaderMaterial;

  // Previous frame state for rebase-immune temporal reprojection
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

    const hw = Math.max(1, Math.floor(width * 0.5));
    const hh = Math.max(1, Math.floor(height * 0.5));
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

  resize(width: number, height: number): void {
    const hw = Math.max(1, Math.floor(width * 0.5));
    const hh = Math.max(1, Math.floor(height * 0.5));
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

    // Compute camera displacement in km (double -> float32, rebase-immune)
    this._delta.copy(absCam).sub(this.prevAbsCam).multiplyScalar(0.001);
    const jumpKm = this._delta.length();
    const validHist = this.hasHistory && jumpKm < 25.0;

    u.uPrevFwd.value.copy(this.prevFwd);
    u.uPrevRight.value.copy(this.prevRight);
    u.uPrevUpVec.value.copy(this.prevUp);
    u.uPrevTanHalfFov.value = this.prevTanHalfFov;
    u.uPrevAspect.value = this.prevAspect;
    u.uCamDeltaKm.value.copy(this._delta);
    u.uHistoryWeight.value = validHist ? 0.78 : 0.0;
    u.uFrameIdx.value = this.frameIdx++;

    // Ping-pong targets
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

    // Save state for next frame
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
