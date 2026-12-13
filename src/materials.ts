import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL } from './atmosphereLut';
import { cloudShadowMapGLSL } from './clouds';

/**
 * Shared environment uniforms bound to terrain, sea, and vegetation shaders.
 */
export interface SurfaceEnvUniforms {
  uSunDir: { value: THREE.Vector3 };
  uCamPos: { value: THREE.Vector3 };
  uOrigin: { value: THREE.Vector3 };
  uOriginMod: { value: THREE.Vector3 }; // float64 mod(origin, 4096) for sub-mm detail precision
  uCamUp: { value: THREE.Vector3 };
  uCamAltKm: { value: number };
  uPlanetR: { value: number };
  uSunIntensity: { value: number };
  uTransmittanceLut: { value: THREE.Texture | null };
  uMultiScatterLut: { value: THREE.Texture | null };
  uSkyViewLut: { value: THREE.Texture | null };
  uWeatherMap: { value: THREE.Texture | null };
  uCloudTime: { value: number };
  uCloudCover: { value: number };
  uCloudShadow: { value: number };
  uMobile?: { value: number };
}

// 4096 m periodic 3D value noise with exact analytic spatial gradient (sub-mm float32 precision)
const PERIODIC_NOISE_GLSL = /* glsl */ `
float pHash13(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

// Returns vec4(value in [0,1], dVal/dx, dVal/dy, dVal/dz) with exact integer period
vec4 pNoise3Grad(vec3 x, float period) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  vec3 u = f * f * (3.0 - 2.0 * f);
  vec3 du = 6.0 * f * (1.0 - f);

  vec3 i0 = mod(i, period);
  vec3 i1 = mod(i + 1.0, period);

  float a = pHash13(vec3(i0.x, i0.y, i0.z));
  float b = pHash13(vec3(i1.x, i0.y, i0.z));
  float c = pHash13(vec3(i0.x, i1.y, i0.z));
  float d = pHash13(vec3(i1.x, i1.y, i0.z));
  float e = pHash13(vec3(i0.x, i0.y, i1.z));
  float f1 = pHash13(vec3(i1.x, i0.y, i1.z));
  float g = pHash13(vec3(i0.x, i1.y, i1.z));
  float h = pHash13(vec3(i1.x, i1.y, i1.z));

  float k0 = a;
  float k1 = b - a;
  float k2 = c - a;
  float k3 = e - a;
  float k4 = a - b - c + d;
  float k5 = a - c - e + g;
  float k6 = a - b - e + f1;
  float k7 = -a + b + c - d + e - f1 - g + h;

  float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z
            + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x
            + k7 * u.x * u.y * u.z;
  vec3 grad = du * vec3(
    k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
    k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
    k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
  );
  return vec4(val, grad);
}

// Ridged fracture noise with analytic gradient: crisp rock crevices & angular ledges
vec4 pRidged3Grad(vec3 x, float period) {
  vec4 n = pNoise3Grad(x, period);
  float s = n.x * 2.0 - 1.0;
  float r = 1.0 - abs(s);
  float r2 = r * r;
  // d(r^2)/dx = 2*r * (-sign(s) * 2 * dn/dx)
  float sgn = (s >= 0.0) ? 1.0 : -1.0;
  vec3 g = (-4.0 * r * sgn) * n.yzw;
  return vec4(r2, g);
}
`;

// Fast 1-pass NASA Blue Marble / Himawari-9 Orbital Cloud Shell (active ONLY above 140 km).
// Renders Coriolis-warped mid-latitude cyclones, equatorial ITCZ cloud belt, clear subtropical desert belts,
// parallax drop-shadows on land/ocean below, and warm sunset terminator scattering.
const ORBITAL_CLOUDS_GLSL = /* glsl */ `
float sampleOrbitalCloudDensity(vec3 upN, float cloudTime, float cover) {
  float lat = asin(clamp(upN.y, -1.0, 1.0));
  float absLat = abs(lat) / 1.5707963;
  float zonalDrift = cloudTime * 0.00018 * mix(-0.7, 1.35, smoothstep(0.18, 0.55, absLat));
  float ca = cos(zonalDrift), sa = sin(zonalDrift);
  vec3 p = vec3(upN.x * ca - upN.z * sa, upN.y, upN.x * sa + upN.z * ca);

  // Coriolis synoptic vortex warp -> authentic comma-shaped cyclone spirals
  vec4 w1 = pNoise3Grad(p * 3.8 + vec3(1.7, 4.3, 2.9), 32.0);
  vec4 w2 = pNoise3Grad(p * 9.5 + w1.yzw * 0.42 + vec3(6.1, 2.2, 8.4), 64.0);
  vec3 swirl = cross(upN, w1.yzw * 0.16 + w2.yzw * 0.065);
  vec3 q = normalize(p + swirl);

  float cSyn = pNoise3Grad(q * 6.5   + vec3(3.1, 8.2, 1.4), 64.0).x;
  float cMed = pNoise3Grad(q * 19.0  + vec3(7.4, 2.9, 5.8), 128.0).x;
  float cFin = pNoise3Grad(q * 54.0  + vec3(2.3, 6.7, 9.1), 256.0).x;
  float cWsp = pNoise3Grad(q * 135.0 + vec3(5.2, 1.8, 3.6), 512.0).x;

  // Global climate cloud belts: ITCZ equator + dry subtropical desert belt + mid-latitude storm tracks
  float itcz = 0.21 * exp(-pow(absLat / 0.14, 2.0));
  float subtropClear = -0.15 * exp(-pow((absLat - 0.30) / 0.11, 2.0));
  float midLatStorm = 0.16 * exp(-pow((absLat - 0.58) / 0.19, 2.0));
  float beltBias = itcz + subtropClear + midLatStorm;

  float base = cSyn * 0.46 + cMed * 0.30 + cFin * 0.16 + cWsp * 0.08 + beltBias;
  float thresh = mix(0.69, 0.44, clamp(cover, 0.0, 1.0));
  float dens = smoothstep(thresh, thresh + 0.23, base);
  float wisps = smoothstep(0.40, 0.86, cFin * 0.55 + cWsp * 0.45);
  return clamp(dens * (0.62 + 0.52 * wisps), 0.0, 0.95);
}

vec3 applyOrbitalClouds(
  vec3 surfCol,
  vec3 upN,
  vec3 sunDir,
  float sunH,
  float camAltKm,
  float cloudTime,
  float cover,
  vec3 sunIrrad,
  vec3 skyFill
) {
  float orbW = smoothstep(140.0, 290.0, camAltKm) * smoothstep(0.01, 0.15, cover);
  if (orbW <= 0.001) return surfCol;

  float dens = sampleOrbitalCloudDensity(upN, cloudTime, cover);
  vec3 shDir = normalize(upN + sunDir * 0.0028);
  float shDens = sampleOrbitalCloudDensity(shDir, cloudTime, cover);
  float shadowFactor = 1.0 - shDens * 0.58 * smoothstep(-0.02, 0.18, sunH) * orbW;
  vec3 shadowedSurf = surfCol * shadowFactor;

  if (dens <= 0.002) return shadowedSurf;

  float litNdl = smoothstep(-0.09, 0.22, sunH);
  float termWarm = exp(-pow((sunH - 0.02) / 0.09, 2.0));
  vec3 cloudSunTint = mix(vec3(0.98, 0.99, 1.02), vec3(1.18, 0.62, 0.32), termWarm * 0.72);
  vec3 cloudCol = cloudSunTint * (sunIrrad * (0.30 + 0.70 * max(sunH, 0.0)) * litNdl * 0.94 + skyFill * 0.28 * litNdl);
  float edgeBoost = 1.0 + clamp((dens - shDens) * 0.48, -0.18, 0.28) * litNdl;
  cloudCol *= edgeBoost;

  float alpha = dens * orbW * 0.92;
  return mix(shadowedSurf, cloudCol, alpha);
}
`;

/**
 * AAA Earth Terrain PBR Material (Linear HDR output for RendererPipeline).
 *
 * Features:
 *  - 5-scale world-anchored periodic procedural PBR detail (256m -> 0.65m) with zero float32 jitter
 *  - Ridged fracture cliff rock + tilted sedimentary strata + mossy ledges + crevice AO
 *  - Lush shaded forest floor undergrowth (grounds 3D trees seamlessly) + dappled meadow grass
 *  - Wind-rippled dry sand + glossy mirror-wet wave-wash beach band (roughness 0.08)
 *  - Sparkling wind-scoured alpine snow with physical cyan-blue shadow subsurface tint
 *  - Blue Marble calibrated orbital biome albedos (rich emerald rainforests, ochre deserts, boreal taiga)
 *  - GGX PBR microfacet specular + Multi-Scatter sky hemisphere ambient + 1-tap cloud shadows
 *  - Detailed night-side metropolitan city light networks
 */
export function makePlanetMaterial(env: SurfaceEnvUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSunDir: env.uSunDir,
      uCamPos: env.uCamPos,
      uOrigin: env.uOrigin,
      uOriginMod: env.uOriginMod,
      uCamUp: env.uCamUp,
      uCamAltKm: env.uCamAltKm,
      uPlanetR: env.uPlanetR,
      uSunIntensity: env.uSunIntensity,
      uTransmittanceLut: env.uTransmittanceLut,
      uMultiScatterLut: env.uMultiScatterLut,
      uSkyViewLut: env.uSkyViewLut,
      uWeatherMap: env.uWeatherMap,
      uCloudTime: env.uCloudTime,
      uCloudCover: env.uCloudCover,
      uCloudShadow: env.uCloudShadow,
      uMobile: env.uMobile ?? { value: 0 },
      uTime: { value: 0 },
      uWire: { value: 0 },
      uDetail: { value: 1 },
      uLampPos: { value: new THREE.Vector3() },
      uLampOn: { value: 0 },
    },
    vertexShader: /* glsl */ `
      #include <common>
      attribute vec3 center;
      attribute vec3 aGrid;
      attribute vec3 color;
      attribute vec4 aBiome;
      attribute vec4 aFeature;
      varying vec3 vN;
      varying vec3 vGrid;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying vec4 vBiome;
      varying vec4 vFeature;
      void main() {
        vN = normalize(mat3(modelMatrix) * normal);
        vGrid = aGrid;
        vCol = color;
        vBiome = aBiome;
        vFeature = aFeature;
        vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      uniform vec3 uOrigin;
      uniform vec3 uOriginMod;
      uniform vec3 uCamUp;
      uniform float uCamAltKm;
      uniform float uPlanetR;
      uniform float uSunIntensity;
      uniform sampler2D uTransmittanceLut;
      uniform sampler2D uMultiScatterLut;
      uniform sampler2D uSkyViewLut;
      uniform sampler2D uWeatherMap;
      uniform float uCloudTime;
      uniform float uCloudCover;
      uniform float uCloudShadow;
      uniform float uMobile;
      uniform float uTime;
      uniform float uWire;
      uniform float uDetail;
      uniform vec3 uLampPos;
      uniform float uLampOn;

      varying vec3 vN;
      varying vec3 vGrid;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying vec4 vBiome;
      varying vec4 vFeature;

      ${atmosphereCommonGLSL}
      ${cloudShadowMapGLSL}
      ${PERIODIC_NOISE_GLSL}
      ${ORBITAL_CLOUDS_GLSL}

      void main() {
        vec3 N0 = normalize(vN);
        vec3 V = normalize(uCamPos - vWorld);
        float dist = distance(uCamPos, vWorld);

        // Precision-safe planet-centered unit direction (km-scale, zero 6.37e6 cancellation)
        vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm) + (vWorld - uCamPos) * 0.001;
        float rKm = length(roKm);
        vec3 upN = roKm / max(rKm, 1e-4);

        // Smooth per-vertex biome & procedural world feature payloads
        float h = vBiome.x;
        float vSlope = vBiome.y;
        float moist = vBiome.z;
        float latRad = vBiome.w;
        float riverFeat  = clamp(vFeature.x, 0.0, 1.0);
        float canyonFeat = clamp(vFeature.y, 0.0, 1.0);
        float urbanFeat  = clamp(vFeature.z, 0.0, 1.0);
        float forestFeat = clamp(vFeature.w, 0.0, 1.0);
        float gSlope = clamp(1.0 - max(dot(N0, upN), 0.0), 0.0, 1.0);
        float slope = max(vSlope, sqrt(gSlope) * 1.18);

        // ---- 5-Scale Precision-Safe Periodic Procedural Detail (256m -> 0.65m) ----
        vec3 detailP = vWorld + uOriginMod;
        float wMacro = 1.0 - smoothstep(18000.0, 90000.0, dist);
        float wMid   = 1.0 - smoothstep(4500.0, 26000.0, dist);
        float wFine  = 1.0 - smoothstep(650.0, 4200.0, dist);
        float wClose = 1.0 - smoothstep(90.0, 680.0, dist);
        float wMicro = 1.0 - smoothstep(14.0, 120.0, dist);

        vec4 nMacro = vec4(0.5, 0.0, 0.0, 0.0);
        vec4 nMid   = vec4(0.5, 0.0, 0.0, 0.0);
        vec4 nFine  = vec4(0.5, 0.0, 0.0, 0.0);
        vec4 nClose = vec4(0.5, 0.0, 0.0, 0.0);
        vec4 nMicro = vec4(0.5, 0.0, 0.0, 0.0);
        vec4 rRock  = vec4(0.5, 0.0, 0.0, 0.0);

        // Orbital planetary macro variation (mobile fast path skips second 3D noise pass)
        float orbMacro = pNoise3Grad(upN * 26.0 + vec3(4.1, 7.3, 2.9), 128.0).x;
        float orbMeso  = (uMobile > 0.5) ? orbMacro : pNoise3Grad(upN * 110.0 + vec3(9.2, 1.7, 6.4), 512.0).x;
        float orbVar = (orbMacro - 0.5) * 0.65 + (orbMeso - 0.5) * 0.35;

        if (uDetail > 0.5) {
          if (wMacro > 0.001) nMacro = pNoise3Grad(detailP * (1.0 / 256.0), 16.0);
          if (wMid   > 0.001) nMid   = pNoise3Grad(detailP * (1.0 / 64.0),  64.0);
          if (wFine  > 0.001) nFine  = pNoise3Grad(detailP * (1.0 / 16.0),  256.0);
          if (wClose > 0.001) nClose = pNoise3Grad(detailP * (1.0 / 4.0),   1024.0);
          if (uMobile < 0.5) {
            if (wMicro > 0.001) nMicro = pNoise3Grad(detailP * (1.0 / 0.8),   5120.0);
            // Only evaluate ridged rock fracture noise on steep slopes, canyons, or alpine rock!
            if (wFine  > 0.001 && (slope > 0.22 || canyonFeat > 0.08 || h > 1400.0)) {
              rRock = pRidged3Grad(detailP * (1.0 / 12.0), 341.0);
            }
          }
        }

        float macroVar = (nMacro.x - 0.5) * 0.55 * wMacro
                       + (nMid.x   - 0.5) * 0.45 * wMid
                       + (nFine.x  - 0.5) * 0.25 * wFine
                       + orbVar * 0.30 * (1.0 - wMacro);

        // ---- Continuous AAA Biome Splatting ----
        float latNorm = abs(latRad) / (0.5 * ATMO_PI);
        float temp = pow(latNorm, 1.35) * (3400.0 / 3000.0)
                   + (h / 6000.0) * 0.55
                   - moist * 0.06;
        float snowH = 3350.0 - temp * 2950.0 + macroVar * 210.0;

        // Rich, filmic, NASA Blue Marble Next-Gen + MSFS calibrated linear albedos
        vec3 colOceanFloor = mix(vec3(0.06, 0.20, 0.25), vec3(0.008, 0.028, 0.072), clamp(-h / 2200.0, 0.0, 1.0));
        vec3 colSandDry    = mix(vec3(0.48, 0.39, 0.25), vec3(0.57, 0.48, 0.33), nClose.x);
        vec3 colSandWet    = vec3(0.15, 0.125, 0.085);
        // Sahara erg ochre <-> terracotta iron-oxide desert basins <-> pale salt flats
        vec3 desertOchre   = mix(vec3(0.45, 0.31, 0.17), vec3(0.58, 0.43, 0.25), clamp(0.5 + orbVar + (nMid.x - 0.5) * wMid, 0.0, 1.0));
        vec3 desertRed     = vec3(0.42, 0.21, 0.115);
        vec3 colDesert     = mix(desertOchre, desertRed, smoothstep(0.52, 0.85, orbMacro) * 0.55);
        vec3 colSavanna    = mix(vec3(0.22, 0.24, 0.095), vec3(0.32, 0.28, 0.125), clamp(nMid.x * 0.6 + orbMeso * 0.4, 0.0, 1.0));
        vec3 colGrass      = mix(vec3(0.072, 0.165, 0.044), vec3(0.145, 0.215, 0.064), clamp(nMid.x * 0.55 + nClose.x * 0.30 + orbMeso * 0.15, 0.0, 1.0));
        // Equatorial rainforest (deep humid emerald) -> temperate mixed -> boreal spruce taiga
        vec3 colForest     = mix(vec3(0.022, 0.082, 0.026), vec3(0.048, 0.122, 0.038), clamp(nFine.x * 0.55 + orbMeso * 0.45, 0.0, 1.0));
        float tropT        = 1.0 - smoothstep(0.14, 0.32, latNorm);
        float borealT      = smoothstep(0.48, 0.72, latNorm);
        colForest = mix(colForest, vec3(0.018, 0.076, 0.022), tropT * 0.55);
        colForest = mix(colForest, vec3(0.020, 0.060, 0.034), borealT * 0.68);

        vec3 colHighland   = mix(vec3(0.095, 0.145, 0.062), vec3(0.175, 0.160, 0.088), clamp(nMid.x * 0.65 + orbMeso * 0.35, 0.0, 1.0));
        vec3 colTundra     = mix(vec3(0.165, 0.158, 0.118), vec3(0.125, 0.142, 0.095), moist * 0.5 + 0.5);

        // Stratified alpine granite & basalt cliffs with crisp horizontal geology (never wormy brain-coral!)
        float strataPhase = h * 0.14 + nMid.x * 4.0 + nFine.x * 1.4;
        float strata = 0.80 + 0.20 * sin(strataPhase) * (0.65 + 0.35 * sin(strataPhase * 2.6));
        float rockCrevice = mix(0.84, 1.08, rRock.x * 0.5 + nFine.x * 0.5);
        vec3 colRock = mix(vec3(0.14, 0.142, 0.140), vec3(0.26, 0.252, 0.232), clamp(nFine.x * 0.6 + nClose.x * 0.4, 0.0, 1.0)) * strata * rockCrevice;
        // Subtle moss clinging to damper mid-slope rock ledges
        float ledgeMoss = smoothstep(-0.1, 0.35, moist) * (1.0 - smoothstep(0.55, 0.85, slope)) * (1.0 - smoothstep(1400.0, 2200.0, h));
        colRock = mix(colRock, vec3(0.068, 0.125, 0.048), ledgeMoss * 0.38);

        // Grand Canyon / Gorge layered geological sandstone & red-ochre strata (warm in arid plateaus, cool granite in wet highlands)
        float canBand1 = 0.5 + 0.5 * sin(h * 0.13 + nMid.x * 2.4);
        float canBand2 = 0.5 + 0.5 * sin(h * 0.36 + nFine.x * 1.4);
        float canBand3 = 0.5 + 0.5 * sin(h * 0.88 + nFine.x * 0.9);
        vec3 colSandstone = mix(
          mix(vec3(0.34, 0.145, 0.082), vec3(0.55, 0.28, 0.14), canBand1),
          vec3(0.64, 0.46, 0.29),
          canBand2 * 0.52
        );
        colSandstone *= mix(0.84, 1.10, canBand3);
        colSandstone *= mix(0.86, 1.08, rRock.x * 0.50 + nFine.x * 0.50);
        float aridCanyon = 1.0 - smoothstep(-0.12, 0.28, moist);
        vec3 colCanyon = mix(colRock * 0.92, colSandstone, aridCanyon * 0.88);

        vec3 colSnow = vec3(0.84, 0.89, 0.96);

        // Lowland biome blend: desert <-> savanna <-> open sunlit meadow <-> distinct dense forest!
        float savT    = smoothstep(-0.42, -0.14, moist + macroVar * 0.18);
        float grassT  = smoothstep(-0.18,  0.08, moist + macroVar * 0.16);
        // Align dark woodland floor strictly with forestFeat so forest patches match 3D trees 1:1
        float forestT = clamp(max(forestFeat, smoothstep(0.14, 0.45, moist) * (1.0 - wMacro) * 0.75), 0.0, 1.0);
        vec3 colLow = mix(colDesert, colSavanna, savT);
        colLow = mix(colLow, colGrass, grassT);
        colLow = mix(colLow, colForest, forestT);

        // Coastal beach (only on genuinely gentle coves!) vs dark wet coastal rock on fjord walls
        float wetBeachT = 1.0 - smoothstep(0.0, 2.2, h);
        vec3 colBeach = mix(colSandDry, colSandWet, wetBeachT);
        float beachMask = (1.0 - smoothstep(2.2, 8.5 + macroVar * 3.5, h))
                        * smoothstep(-2.0, 0.7, h)
                        * (1.0 - smoothstep(0.07, 0.19, slope));
        float wetCliffMask = (1.0 - smoothstep(0.0, 6.5, h))
                           * smoothstep(-2.5, 0.5, h)
                           * smoothstep(0.13, 0.28, slope);

        float highMask = smoothstep(450.0, 1150.0, h + macroVar * 140.0);
        float tundMask = smoothstep(snowH * 0.48, snowH * 0.68, h);

        vec3 albedo = mix(colLow, colHighland, highMask);
        albedo = mix(albedo, colTundra, tundMask);
        albedo = mix(albedo, colBeach, beachMask);
        albedo = mix(albedo, colRock * 0.55, wetCliffMask);

        // Steep cliffs, canyon walls & alpine scree rock band
        float rockBySlope = smoothstep(0.30, 0.56, slope + macroVar * 0.10);
        float rockByAlt   = smoothstep(snowH * 0.66, snowH * 0.88, h);
        float canyonMask  = smoothstep(0.12, 0.55, canyonFeat) * smoothstep(0.14, 0.34, slope + canyonFeat * 0.35);
        float rockMask    = clamp(max(max(rockBySlope, rockByAlt), canyonMask), 0.0, 1.0);
        vec3 effRockCol   = mix(colRock, colCanyon, smoothstep(0.10, 0.50, canyonFeat));
        albedo = mix(albedo, effRockCol, rockMask);

        float urbanMask = smoothstep(0.10, 0.28, urbanFeat) * (1.0 - rockMask);

        // ---- Human Agricultural Patchwork Fields in Flat Temperate Lowlands (MSFS Realism!) ----
        // Strictly gated so it runs ONLY on flat fertile temperate plains outside forests/cities/rivers!
        float farmZone = smoothstep(10.0, 32.0, h) * (1.0 - smoothstep(220.0, 380.0, h))
                       * (1.0 - smoothstep(0.04, 0.12, slope))
                       * smoothstep(-0.14, 0.08, moist)
                       * (1.0 - smoothstep(0.50, 0.66, latNorm))
                       * (1.0 - forestFeat) * (1.0 - rockMask) * (1.0 - urbanMask)
                       * smoothstep(0.40, 0.66, orbMacro * 0.6 + nMacro.x * 0.4);
        if (farmZone > 0.01 && (wMacro + wMid > 0.001)) {
          vec3 refF = (abs(upN.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
          vec3 eF = normalize(cross(refF, upN));
          vec3 nF = cross(upN, eF);
          // Regional field orientation angle varies gently across valleys (never one rigid world grid!)
          float fAng = floor(orbMacro * 6.0) * 0.52;
          float cf = cos(fAng), sf = sin(fAng);
          vec2 fXY = vec2(dot(detailP, eF), dot(detailP, nF));
          vec2 rXY = vec2(fXY.x * cf - fXY.y * sf, fXY.x * sf + fXY.y * cf);
          vec2 parcelId = floor(rXY / vec2(256.0, 192.0));
          vec2 parcelUv = fract(rXY / vec2(256.0, 192.0));
          float pRoll = pHash13(vec3(mod(parcelId, 16.0), 17.3));
          float pRoll2 = pHash13(vec3(mod(parcelId, 16.0), 43.1));
          // Hedgerow / dirt lane border between parcels
          float border = max(1.0 - smoothstep(0.015, 0.042, min(parcelUv.x, 1.0 - parcelUv.x)),
                             1.0 - smoothstep(0.018, 0.048, min(parcelUv.y, 1.0 - parcelUv.y)));
          // Subtle plowed furrow stripes visible up close
          float furrows = (wClose > 0.01) ? (0.94 + 0.06 * sin(parcelUv.x * 94.0) * wClose) : 1.0;
          vec3 cLoam    = vec3(0.165, 0.118, 0.074);
          vec3 cWheat   = vec3(0.35, 0.28, 0.135);
          vec3 cPasture = vec3(0.095, 0.185, 0.052);
          vec3 cCrop    = vec3(0.155, 0.195, 0.072);
          vec3 fCol = (pRoll < 0.22) ? cLoam : (pRoll < 0.48) ? cWheat : (pRoll < 0.76) ? cPasture : cCrop;
          fCol *= (0.86 + 0.28 * pRoll2) * furrows;
          fCol = mix(fCol, vec3(0.032, 0.075, 0.025), border * 0.72); // tree-lined hedgerows
          albedo = mix(albedo, fCol, farmZone * clamp(wMacro * 0.65 + wMid * 0.45, 0.0, 0.88));
        }

        // ---- Procedural Urban Street Grid & City Plazas (urbanFeat > 0.10) ----
        float streetMask = 0.0;
        if (urbanMask > 0.001) {
          // Local orthogonal city grid aligned to East/North tangent frame
          vec3 refAxis = (abs(upN.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
          vec3 eastDir = normalize(cross(refAxis, upN));
          vec3 northDir = cross(upN, eastDir);
          vec2 cityXY = vec2(dot(detailP, eastDir), dot(detailP, northDir));
          // 64 m city blocks (exact divisor of 4096 m) + 256 m major boulevards
          vec2 blk = fract(cityXY / 64.0);
          vec2 blvd = fract(cityXY / 256.0);
          float dMinor = min(min(blk.x, 1.0 - blk.x), min(blk.y, 1.0 - blk.y));
          float dMajor = min(min(blvd.x, 1.0 - blvd.x), min(blvd.y, 1.0 - blvd.y));
          float roadMinor = 1.0 - smoothstep(0.045, 0.095, dMinor);
          float roadMajor = 1.0 - smoothstep(0.022, 0.048, dMajor);
          float sidewalk  = (1.0 - smoothstep(0.095, 0.135, dMinor)) * (1.0 - roadMinor);
          streetMask = clamp(max(roadMinor * 0.85, roadMajor), 0.0, 1.0);
          // Urban green parks (~15% of city blocks stay lush green)
          float parkRoll = pNoise3Grad(detailP * (1.0 / 128.0) + vec3(5.2, 1.9, 8.3), 32.0).x;
          float isPark = smoothstep(0.68, 0.78, parkRoll) * (1.0 - smoothstep(0.65, 0.85, urbanFeat));
          vec3 colAsphalt  = vec3(0.058, 0.062, 0.068) * (0.90 + 0.20 * nClose.x);
          // Crisp dashed centerlines on major boulevards at close range
          if (wClose > 0.02 && roadMajor > 0.5) {
            float clX = 1.0 - smoothstep(0.002, 0.0045, min(blvd.x, 1.0 - blvd.x));
            float clY = 1.0 - smoothstep(0.002, 0.0045, min(blvd.y, 1.0 - blvd.y));
            float dash = step(0.45, fract((blvd.x + blvd.y) * 18.0));
            colAsphalt = mix(colAsphalt, vec3(0.55, 0.50, 0.26), max(clX, clY) * dash * wClose * 0.75);
          }
          vec3 colConcrete = mix(vec3(0.18, 0.185, 0.19), vec3(0.26, 0.25, 0.235), nFine.x);
          vec3 colSidewalk = vec3(0.27, 0.27, 0.265);
          vec3 colUrban = mix(colConcrete, colSidewalk, sidewalk * wFine * 0.75);
          colUrban = mix(colUrban, colAsphalt, streetMask);
          colUrban = mix(colUrban, vec3(0.065, 0.145, 0.048), isPark * (1.0 - streetMask));
          // Blend urban smoothly into terrain (stronger street detail at mid/close range)
          albedo = mix(albedo, colUrban, urbanMask * (0.55 + 0.45 * wMid));
        }

        // ---- Procedural Riverbanks & Flowing River Water (wide in flat valleys, thin streams on slopes!) ----
        float riverSlopePinch = smoothstep(0.035, 0.14, slope);
        float effRiverFeat = mix(riverFeat, smoothstep(0.66, 0.96, riverFeat), riverSlopePinch);
        float riverWater = smoothstep(0.44, 0.64, effRiverFeat + (nFine.x - 0.5) * 0.08 * wFine)
                         * (1.0 - smoothstep(0.34, 0.58, slope));
        float riverBank  = smoothstep(0.24, 0.46, effRiverFeat) * (1.0 - riverWater) * (1.0 - riverSlopePinch * 0.65);
        if (riverBank > 0.001) {
          vec3 bankCol = mix(vec3(0.24, 0.20, 0.14), vec3(0.14, 0.135, 0.125), smoothstep(0.18, 0.42, slope));
          albedo = mix(albedo, bankCol, riverBank * 0.85);
        }

        // Alpine snow & polar ice caps (wind-drifted onto gentler ledges, stripped off sheer cliffs)
        float snowSlopeAllow = 1.0 - smoothstep(0.42, 0.74, slope);
        float snowMask = smoothstep(snowH - 160.0, snowH + 180.0, h) * snowSlopeAllow * (1.0 - riverWater);
        snowMask = max(snowMask, smoothstep(0.84, 0.94, latNorm));
        albedo = mix(albedo, colSnow, snowMask);

        // Ocean floor below waterline
        float landMask = smoothstep(-2.0, 1.2, h);
        albedo = mix(colOceanFloor, albedo, landMask);

        // Forest undergrowth dark micro-dapple (grounds 3D trees & adds tactile woodland texture!)
        float forestPresence = forestT * (1.0 - highMask * 0.8) * (1.0 - rockMask) * (1.0 - beachMask) * (1.0 - snowMask) * (1.0 - urbanMask) * (1.0 - riverWater) * landMask;
        float canopyDapple = mix(0.56, 1.12, nFine.x * 0.45 + nClose.x * 0.35 + nMicro.x * 0.20);
        albedo *= mix(1.0, canopyDapple, forestPresence * (0.50 * wMid + 0.50 * wFine));

        // ---- Biome PBR Roughness ----
        float rough = mix(0.90, 0.76, rockMask);
        rough = mix(rough, mix(0.78, 0.08, wetBeachT), beachMask); // mirror-wet shoreline sand!
        rough = mix(rough, 0.22, wetCliffMask);                    // wet splash-zone fjord granite
        rough = mix(rough, mix(0.72, 0.52, streetMask), urbanMask);
        rough = mix(rough, 0.18, riverBank);                       // wet river stones/mud
        rough = mix(rough, 0.06, riverWater);                      // mirror-reflective flowing river!
        rough = mix(rough, 0.30, snowMask);                        // crisp snow sparkle

        // ---- High-Frequency Micro-Albedo & Crevice AO (crisp soil, pebbles & grass tufts up close!) ----
        float microAo = 1.0;
        if (uDetail > 0.5) {
          float grit = (nFine.x - 0.5) * 0.26 * wFine
                     + (nClose.x - 0.5) * 0.36 * wClose
                     + (nMicro.x - 0.5) * 0.38 * wMicro;
          // Crisp pebble / grass-tuft micro speckle within ~35 m of camera (desktop only)
          if (wMicro > 0.02 && uMobile < 0.5) {
            float speck = pNoise3Grad(detailP * (1.0 / 0.22), 18618.0).x;
            grit += (speck - 0.5) * 0.28 * wMicro * (1.0 - urbanMask * 0.6);
          }
          albedo *= (1.0 + grit * (1.0 - snowMask * 0.65));
          // Crevice ambient occlusion in rock fissures & forest floor (subtle, never dark blotches)
          float rockAo = mix(1.0, mix(0.84, 1.04, rRock.x * 0.5 + nFine.x * 0.5), rockMask * wFine);
          float closeAo = mix(0.76, 1.08, nClose.x * 0.6 + nMicro.x * 0.4);
          microAo = rockAo * mix(1.0, closeAo, clamp(wClose * 0.72 + wMicro * 0.28, 0.0, 1.0));
        }

        // ---- Crisp Multi-Scale Analytic Micro-Normals (tangent-projected 3D gradient) ----
        vec3 N = N0;
        if (uDetail > 0.5 && (wMid > 0.001 || wFine > 0.001 || wClose > 0.001)) {
          float bumpScale = mix(0.45, 0.92, rockMask);
          bumpScale = mix(bumpScale, 0.20, snowMask);
          bumpScale = mix(bumpScale, 0.24, beachMask);
          float canopyBump = forestPresence * 0.75;

          vec3 g = vec3(0.0);
          g += nMid.yzw   * (0.28 * wMid   * (bumpScale * 0.55 + canopyBump * 0.65));
          g += nFine.yzw  * (0.50 * wFine  * (bumpScale + canopyBump));
          g += nClose.yzw * (0.50 * wClose * bumpScale);
          g += nMicro.yzw * (0.42 * wMicro * bumpScale);
          // Subtle rock fracture + horizontal geological strata shelves (eliminates wormy ridged bump!)
          g += rRock.yzw  * (0.11 * wFine * rockMask);
          if (rockMask > 0.05) {
            float shelfGrad = cos(h * 0.28 + nMid.x * 2.2) * 0.28 + cos(h * 0.75 + nFine.x * 1.2) * 0.15;
            g += upN * (shelfGrad * rockMask * (0.45 * wMid + 0.55 * wFine));
          }

          // Wind-rippled beach sand & snow sastrugi micro-ripples
          float rippleMask = max(beachMask * (1.0 - wetBeachT), snowMask * 0.65) * wMicro;
          if (rippleMask > 0.01) {
            float ripFreq = 2.8;
            float rip = cos(detailP.x * ripFreq + detailP.z * 1.4 + nClose.x * 3.0);
            g += vec3(rip * 0.22, 0.0, rip * 0.11) * rippleMask;
          }

          g -= N0 * dot(g, N0);
          N = normalize(N0 - g * 0.78 * (1.0 - riverWater));
        }

        // Animated flowing river water normal (smooth level water plane + gentle current ripples)
        if (riverWater > 0.01) {
          vec4 rv1 = pNoise3Grad(detailP * (1.0 / 18.0) + vec3(uTime * 0.24, 0.0, -uTime * 0.16), 256.0);
          vec4 rv2 = (wClose > 0.001)
            ? pNoise3Grad(detailP * (1.0 / 5.0) + vec3(-uTime * 0.34, 0.0, uTime * 0.25), 1024.0)
            : vec4(0.5, 0.0, 0.0, 0.0);
          vec3 rg = rv1.yzw * (0.16 * wFine) + rv2.yzw * (0.12 * wClose);
          rg -= upN * dot(rg, upN);
          vec3 Nriver = normalize(upN - rg);
          N = normalize(mix(N, Nriver, riverWater));
        }

        // ---- Physical Direct Sun + Sky Ambient + GGX Specular ----
        float sunH = dot(upN, uSunDir);
        vec2 tSunPlanet = atmoRaySphere(roKm, uSunDir, ATMO_RE - 0.08);
        float planetLit = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;
        vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
        vec3 sunIrrad = sunTrans * uSunIntensity * 0.135;

        float cShadow = (uCloudShadow > 0.5 && uMobile < 0.5)
          ? evalCloudShadowMap(uWeatherMap, vWorld, uCamPos, uCamUp, uCamAltKm, uSunDir, uCloudTime, uCloudCover)
          : 1.0;

        // Soft grazing self-shadowing emphasis on steep ridges
        float ndlRaw = dot(N, uSunDir);
        float ndlGeo = dot(N0, uSunDir);
        float selfShadow = smoothstep(-0.08, 0.14, ndlGeo);
        float ndl = max(ndlRaw, 0.0) * (0.25 + 0.75 * selfShadow);
        vec3 direct = albedo * ndl * sunIrrad * cShadow;

        // GGX microfacet specular (wet shoreline mirror glint, sunlit snow crystals, alpine rock)
        vec3 H = normalize(V + uSunDir);
        float ndh = max(dot(N, H), 0.0);
        float ndv = max(dot(N, V), 0.001);
        float a = rough * rough;
        float a2 = a * a;
        float denom = ndh * ndh * (a2 - 1.0) + 1.0;
        float D = a2 / (ATMO_PI * denom * denom + 1e-5);
        float f0 = mix(0.035, 0.06, beachMask * wetBeachT);
        float fres = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
        float spec = min((D * fres) / (4.0 * ndv * max(ndl, 0.05) + 0.25), 4.5);
        float specStrength = mix(0.28, 0.85, max(beachMask * wetBeachT, snowMask * 0.7));
        direct += vec3(spec) * sunIrrad * max(ndlRaw, 0.0) * cShadow * specStrength;

        // Physical Sky Hemisphere Ambient (cool blue shadow fill from Multi-Scatter LUT)
        vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunIntensity;
        float dayAmt = smoothstep(-0.14, 0.14, sunH);
        vec3 skyFill = max(skyMs * 0.58, vec3(0.003, 0.004, 0.009));
        // Snow shadows pick up crisp alpine sky-blue subsurface tint
        vec3 snowShadowTint = mix(vec3(1.0), vec3(0.76, 0.88, 1.15), snowMask * (1.0 - ndl));
        float hemi = 0.45 + 0.55 * max(dot(N, upN), 0.0);
        vec3 ambient = albedo * skyFill * snowShadowTint * hemi * microAo * (0.06 + 0.94 * dayAmt);

        vec3 col = direct * mix(1.0, microAo, 0.45) + ambient;

        // ---- Underwater Seabed Sun Caustics (dancing turquoise light on shallow ocean floor) ----
        if (h < 0.5 && (wMid + wFine > 0.001)) {
          float seaDepth = max(-h, 0.0);
          float caustFade = smoothstep(0.0, 1.0, seaDepth) * exp(-seaDepth / 26.0) * (0.45 * wMid + 0.55 * wFine);
          if (caustFade > 0.002) {
            vec3 cp1 = detailP * (1.0 / 6.0) + vec3(uTime * 0.35, 0.0, -uTime * 0.25);
            vec3 cp2 = detailP * (1.0 / 4.2) + vec3(-uTime * 0.28, 0.0, uTime * 0.32);
            float c1 = 1.0 - abs(pNoise3Grad(cp1, 512.0).x * 2.0 - 1.0);
            float c2 = 1.0 - abs(pNoise3Grad(cp2, 512.0).x * 2.0 - 1.0);
            float caust = pow(clamp(c1 * c2 * 1.45, 0.0, 1.0), 3.0);
            col += vec3(0.32, 0.86, 0.94) * caust * sunIrrad * max(sunH, 0.0) * cShadow * caustFade * 1.65;
          }
        }

        // ---- Flowing River Water Shading (Fresnel Sky Reflection + Rapids Foam + Turquoise Depth) ----
        if (riverWater > 0.005 && landMask > 0.2) {
          vec3 rivBody = mix(vec3(0.014, 0.085, 0.115), vec3(0.045, 0.22, 0.20), smoothstep(0.05, 0.35, canyonFeat));
          vec3 rivLit = rivBody * (sunIrrad * max(dot(N, uSunDir), 0.0) * cShadow + skyFill * (0.06 + 0.94 * dayAmt));
          float rNdv = max(dot(N, V), 0.0);
          float rFres = 0.02 + 0.98 * pow(1.0 - rNdv, 5.0);
          vec3 rRefl = reflect(-V, N);
          if (dot(rRefl, upN) < 0.02) rRefl = normalize(rRefl + upN * (0.02 - dot(rRefl, upN)));
          vec3 rSky = (uCamAltKm < 90.0)
            ? texture2D(uSkyViewLut, skyDirToUv(rRefl, uCamUp, uSunDir)).rgb * 0.80
            : skyFill * 0.75;
          rSky *= (0.48 + 0.52 * cShadow);
          vec3 rSpec = vec3(min(D * rFres * 0.28, 12.0)) * sunIrrad * max(ndlRaw, 0.0) * cShadow;
          vec3 riverCol = mix(rivLit, rSky, clamp(rFres * 0.88, 0.0, 0.90)) + rSpec;
          // Whitewater rapids strictly on genuinely steep mountain river cascades (never calm estuaries)
          float rapids = smoothstep(0.22, 0.48, slope) * smoothstep(0.58, 0.86, nClose.x * 0.55 + nMicro.x * 0.45) * wFine;
          vec3 foamCol = vec3(0.85, 0.90, 0.94) * (sunIrrad * max(ndl, 0.2) * cShadow + skyFill * dayAmt);
          riverCol = mix(riverCol, foamCol, clamp(rapids * 0.42, 0.0, 0.42));
          col = mix(col, riverCol, riverWater);
        }

        // ---- Night-Side City Lights (100% synced to procedural urban zones + orbital glow!) ----
        float night = smoothstep(0.05, -0.08, sunH);
        if (night > 0.001 && h > 2.0 && h < 1600.0 && slope < 0.30) {
          // Subtle warm sodium streetlamps along avenues so glowing 3D skyscraper windows stand out crisply
          if (urbanMask > 0.01) {
            float lampDash = smoothstep(0.46, 0.86, nClose.x * 0.65 + nMicro.x * 0.35);
            float streetGlow = (streetMask * (0.10 + 0.36 * lampDash) + (1.0 - streetMask) * 0.04 * lampDash) * urbanFeat;
            vec3 stCol = mix(vec3(1.15, 0.56, 0.16), vec3(1.55, 0.95, 0.42), smoothstep(0.55, 0.90, urbanFeat));
            col += stCol * streetGlow * night * 0.52;
          }
          // Macro orbital city lights glow (visible from space when L0..L4 tiles are coarse)
          float habLat = exp(-pow((abs(latRad) - 0.50) / 0.48, 2.0));
          float habMoist = smoothstep(-0.42, -0.02, moist);
          float coastal = 0.50 + 0.85 * exp(-h / 220.0);
          float cl1 = pNoise3Grad(upN * 14.0, 64.0).x;
          float cl2 = pNoise3Grad(upN * 78.0 + vec3(7.3, 2.9, 5.1), 256.0).x;
          float pop = smoothstep(0.46, 0.72, cl1) * smoothstep(0.44, 0.68, cl2) * habLat * habMoist * coastal;
          if (pop > 0.002) {
            float sp = pNoise3Grad(upN * 820.0 + vec3(3.7, 9.1, 1.3), 2048.0).x;
            float web = 1.0 - abs(pNoise3Grad(upN * 260.0 + vec3(1.2, 5.4, 8.8), 1024.0).x * 2.0 - 1.0);
            float roadGlow = pow(web, 7.0) * 0.55;
            float lights = pop * (smoothstep(0.48, 0.76, sp) + roadGlow) * (1.0 - wMid * 0.75);
            vec3 cityCol = mix(vec3(2.2, 1.25, 0.48), vec3(3.2, 2.4, 1.4), smoothstep(0.55, 0.90, sp));
            col += cityCol * lights * night * (1.0 - snowMask);
          }
        }

        // ---- Orbital NASA Blue Marble Cloud Shell + Parallax Shadows (active ONLY above 140 km!) ----
        col = applyOrbitalClouds(col, upN, uSunDir, sunH, uCamAltKm, uCloudTime, uCloudCover, sunIrrad, skyFill);

        // ---- Lander Floodlight Pool ----
        if (uLampOn > 0.001) {
          vec3 toLamp = uLampPos - vWorld;
          float d2 = max(dot(toLamp, toLamp), 4.0);
          float atten = min(uLampOn * 3.0e4 / d2, 30.0);
          float ndlLamp = clamp(dot(N, normalize(toLamp)), 0.0, 1.0);
          float near = smoothstep(1.5, 5.0, sqrt(d2));
          col += vec3(1.0, 0.96, 0.88) * (ndlLamp * atten * near) * albedo * 6.0;
        }

        // ---- Wireframe overlay ----
        if (uWire > 0.5) {
          float fx = fwidth(vGrid.x) + 1e-6;
          float fy = fwidth(vGrid.y) + 1e-6;
          float b = min(min(vGrid.x, 64.0 - vGrid.x), min(vGrid.y, 64.0 - vGrid.y));
          float boundary = 1.0 - clamp(min(b / fx, b / fy), 0.0, 1.0);
          vec2 gf = abs(fract(vGrid.xy - 0.5) - 0.5);
          float grid = 1.0 - clamp(min(gf.x / fx, gf.y / fy), 0.0, 1.0);
          float fade = clamp((0.25 - max(fx, fy)) / 0.125, 0.0, 1.0);
          float line = max(boundary, grid * fade) * (1.0 - vGrid.z);
          col = mix(col, vec3(0.95), line * 0.85);
        }

        gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
      }
    `,
  });
}

/**
 * AAA Spherical Ocean PBR Material (Linear HDR output for RendererPipeline).
 *
 * Features:
 *  - 8-wave multi-directional Gerstner-like swell + cross-swell + chop + capillary ripples
 *    (exact 4096m periodic harmonics -> zero rebase seams, triplanar spherical -> zero pole stretch)
 *  - Rich Beer-Lambert turquoise-to-sapphire depth absorption + sunlit wave-crest SSS glow
 *  - Dynamic wind-chop whitecaps + multi-band animated breaking shoreline surf & lacy foam
 *  - Physical Fresnel Sky-View LUT reflection + cloud reflection + dazzling HDR GGX sun-glitter
 */
export function makeSeaMaterial(env: SurfaceEnvUniforms): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSunDir: env.uSunDir,
      uCamPos: env.uCamPos,
      uOrigin: env.uOrigin,
      uOriginMod: env.uOriginMod,
      uCamUp: env.uCamUp,
      uCamAltKm: env.uCamAltKm,
      uPlanetR: env.uPlanetR,
      uSunIntensity: env.uSunIntensity,
      uTransmittanceLut: env.uTransmittanceLut,
      uMultiScatterLut: env.uMultiScatterLut,
      uSkyViewLut: env.uSkyViewLut,
      uWeatherMap: env.uWeatherMap,
      uCloudTime: env.uCloudTime,
      uCloudCover: env.uCloudCover,
      uCloudShadow: env.uCloudShadow,
      uMobile: env.uMobile ?? { value: 0 },
      uTime: { value: 0 },
      uWire: { value: 0 },
      uFovTan: { value: Math.tan(THREE.MathUtils.degToRad(60) * 0.5) },
      uViewportH: { value: 1000 },
    },
    vertexShader: /* glsl */ `
      #include <common>
      uniform float uFovTan;
      uniform float uViewportH;
      attribute vec3 center;
      attribute float aDepth;
      varying vec3 vN;
      varying vec3 vWorld;
      varying float vDepth;
      varying float vPxPerM;
      void main() {
        vN = normalize(mat3(modelMatrix) * normal);
        vDepth = aDepth;
        vec3 wPos = (modelMatrix * vec4(position, 1.0)).xyz;
        vWorld = wPos;
        float dist = distance(cameraPosition, wPos);
        vPxPerM = dist * 2.0 * uFovTan / max(uViewportH, 1.0);
        gl_Position = projectionMatrix * viewMatrix * vec4(wPos, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      uniform vec3 uOrigin;
      uniform vec3 uOriginMod;
      uniform vec3 uCamUp;
      uniform float uCamAltKm;
      uniform float uPlanetR;
      uniform float uSunIntensity;
      uniform sampler2D uTransmittanceLut;
      uniform sampler2D uMultiScatterLut;
      uniform sampler2D uSkyViewLut;
      uniform sampler2D uWeatherMap;
      uniform float uCloudTime;
      uniform float uCloudCover;
      uniform float uCloudShadow;
      uniform float uMobile;
      uniform float uTime;
      uniform float uWire;

      varying vec3 vN;
      varying vec3 vWorld;
      varying float vDepth;
      varying float vPxPerM;

      ${atmosphereCommonGLSL}
      ${cloudShadowMapGLSL}
      ${PERIODIC_NOISE_GLSL}
      ${ORBITAL_CLOUDS_GLSL}

      // Organic multi-scale ocean wave & wind-gust spectrum (ZERO plaid grids, ZERO Nyquist moire!)
      // Uses domain-warped non-orthogonal 3D periodic gradient noise + curved wind-modulated swells,
      // strictly filtered by foreshortened pixel footprint (pxFoot).
      vec4 evalOrganicOcean(
        vec3 N0,
        vec3 up,
        vec3 detailP,
        float wMacro,
        float wSwell,
        float wMid,
        float wFine,
        float wMicro,
        float surfCalm,
        out float outWindPatch,
        out float outUnresolvedVar
      ) {
        // Build smooth wind-aligned tangent drift so gusts form natural streaks across the sea
        vec3 refA = (abs(up.y) < 0.92) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 east = normalize(cross(refA, up));
        vec3 north = cross(up, east);
        vec3 windDir = normalize(east * 0.82 + north * 0.57);
        vec3 crossDir = normalize(cross(up, windDir));

        // Macro wind-gust streaks & glassy calm slicks (180 m .. 1 km scale, always smooth)
        vec4 gBig  = pNoise3Grad(detailP * (1.0 / 512.0) + windDir * (uTime * 0.012), 8.0);
        vec4 gMed  = pNoise3Grad(detailP * (1.0 / 128.0) + windDir * (uTime * 0.025) + crossDir * 3.7, 32.0);
        float gustRaw = gBig.x * 0.62 + gMed.x * 0.38;
        float windPatch = smoothstep(0.18, 0.84, gustRaw); // 0 = glassy calm slick, 1 = wind-ruffled chop
        outWindPatch = windPatch;

        // Domain-warped organic coordinates so waves curve naturally instead of forming ruler-straight lines
        vec3 warp = (gBig.yzw * 18.0 + gMed.yzw * 7.5);
        warp -= up * dot(warp, up);
        vec3 wp = detailP + warp;

        vec3 g = vec3(0.0);
        float crest = 0.0;
        float gustAmp = mix(0.28, 1.22, windPatch) * surfCalm;

        // 1. Long curved ocean swells (~160..280 m) - directional but organically warped
        if (wMacro > 0.001) {
          float sw1 = dot(wp, windDir) * (6.2831853 / 220.0) - uTime * 0.55 + gBig.x * 2.8;
          float sw2 = dot(wp, normalize(windDir * 0.65 - crossDir * 0.76)) * (6.2831853 / 145.0) - uTime * 0.72 + gMed.x * 2.4;
          float e1 = exp(sin(sw1) - 1.0);
          float e2 = exp(sin(sw2) - 1.0);
          g += windDir * (cos(sw1) * e1 * 0.14 * wMacro * (0.55 + 0.45 * gustAmp));
          g += normalize(windDir * 0.65 - crossDir * 0.76) * (cos(sw2) * e2 * 0.10 * wMacro * (0.55 + 0.45 * gustAmp));
          crest += (e1 * 0.34 + e2 * 0.24) * wMacro * gustAmp;
        }

        // 2. Non-orthogonal 3D periodic gradient octaves (completely isotropic & organic, zero grid!)
        if (wSwell > 0.001) {
          vec4 o1 = pNoise3Grad(wp * (1.0 / 64.0) + windDir * (uTime * 0.09) + vec3(1.3, 4.7, 2.1), 64.0);
          g += o1.yzw * (0.28 * wSwell * gustAmp);
          crest += smoothstep(0.45, 0.85, o1.x) * 0.24 * wSwell * gustAmp;
        }
        if (wMid > 0.001) {
          vec4 o2 = pNoise3Grad(wp * (1.0 / 24.0) - windDir * (uTime * 0.15) + crossDir * (uTime * 0.06) + vec3(7.1, 2.3, 5.9), 170.0);
          g += o2.yzw * (0.26 * wMid * gustAmp);
          crest += smoothstep(0.48, 0.88, o2.x) * 0.18 * wMid * gustAmp;
        }
        if (wFine > 0.001 && uMobile < 0.5) {
          vec4 o3 = pNoise3Grad(detailP * (1.0 / 8.0) + windDir * (uTime * 0.24) - crossDir * (uTime * 0.14) + vec3(3.9, 8.2, 1.4), 512.0);
          g += o3.yzw * (0.22 * wFine * gustAmp);
          crest += smoothstep(0.52, 0.90, o3.x) * 0.12 * wFine * gustAmp;
        }
        if (wMicro > 0.001 && uMobile < 0.5) {
          vec4 o4 = pNoise3Grad(detailP * (1.0 / 2.5) - windDir * (uTime * 0.42) + crossDir * (uTime * 0.28) + vec3(9.4, 5.1, 6.8), 1638.0);
          g += o4.yzw * (0.15 * wMicro * gustAmp);
        }

        // Unresolved sub-pixel wave slope variance -> folded cleanly into PBR roughness (Toksvig filtering)
        outUnresolvedVar = ((1.0 - wMid) * 0.28 + (1.0 - wFine) * 0.42 + (1.0 - wMicro) * 0.30) * gustAmp;

        // Tangent-project and softly clamp slope magnitude so grazing waves never invert or turn patchy
        g -= N0 * dot(g, N0);
        float gLen = length(g);
        if (gLen > 0.48) g *= (0.48 / gLen);
        return vec4(normalize(N0 - g * 0.68), crest);
      }

      void main() {
        vec3 V = normalize(uCamPos - vWorld);
        vec3 N0 = normalize(vN);

        vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm) + (vWorld - uCamPos) * 0.001;
        float rKm = length(roKm);
        vec3 up = roKm / max(rKm, 1e-4);
        vec3 detailP = vWorld + uOriginMod;

        // Strict foreshortened pixel footprint on the ocean plane (meters/pixel) -> kills all grazing moire!
        float viewCos = max(abs(dot(N0, V)), 0.12);
        float pxFoot = vPxPerM / viewCos;
        float wMacro = 1.0 - smoothstep(46.0,  140.0, pxFoot);
        float wSwell = 1.0 - smoothstep(18.0,  62.0,  pxFoot);
        float wMid   = 1.0 - smoothstep(7.0,   24.0,  pxFoot);
        float wFine  = 1.0 - smoothstep(2.2,   8.0,   pxFoot);
        float wMicro = 1.0 - smoothstep(0.65,  2.4,   pxFoot);
        float farW = wMacro;
        float midW = wMid;
        float nearW = wFine;

        float surfCalm = clamp(vDepth / 16.0, 0.22, 1.0);
        float windPatch = 0.5;
        float unresolvedVar = 0.0;
        vec4 waveRes = (wMacro > 0.001)
          ? evalOrganicOcean(N0, up, detailP, wMacro, wSwell, wMid, wFine, wMicro, surfCalm, windPatch, unresolvedVar)
          : vec4(N0, 0.0);
        vec3 N = waveRes.xyz;
        float waveCrest = waveRes.w;

        float sunH = dot(up, uSunDir);
        vec2 tSunPlanet = atmoRaySphere(roKm, uSunDir, ATMO_RE - 0.08);
        float planetLit = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;
        vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
        vec3 sunIrrad = sunTrans * uSunIntensity * 0.135;

        float cShadow = (uCloudShadow > 0.5 && uMobile < 0.5)
          ? evalCloudShadowMap(uWeatherMap, vWorld, uCamPos, uCamUp, uCamAltKm, uSunDir, uCloudTime, uCloudCover)
          : 1.0;

        // Rich Beer-Lambert Depth Absorption + subtle natural ocean-current color variation
        float currVar = (uMobile > 0.5) ? 0.5 : pNoise3Grad(up * 28.0 + vec3(2.1, 6.4, 3.8), 128.0).x;
        vec3 ultraShallow = vec3(0.085, 0.36, 0.35);
        vec3 midTeal      = mix(vec3(0.014, 0.105, 0.155), vec3(0.022, 0.135, 0.165), currVar);
        vec3 deepSapphire = mix(vec3(0.0025, 0.015, 0.052), vec3(0.0055, 0.026, 0.068), currVar * 0.65 + windPatch * 0.35);
        float t1 = 1.0 - exp(-vDepth / 10.0);
        float t2 = 1.0 - exp(-vDepth / 58.0);
        vec3 bodyAlbedo = mix(mix(ultraShallow, midTeal, t1), deepSapphire, t2);

        float ndl = max(dot(N0, uSunDir), 0.0);
        vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunIntensity;
        float dayAmt = smoothstep(-0.14, 0.14, sunH);

        // Hide vertical LOD tile skirts when viewing from underwater so no curtain walls appear below the surface
        if (uCamAltKm < 0.002) {
          vec3 faceN = cross(dFdx(vWorld), dFdy(vWorld));
          float fnLen = length(faceN);
          if (fnLen > 1e-9 && abs(dot(faceN / fnLen, up)) < 0.5) discard;
        }

        // Underwater view looking UP at the ocean surface: Snell's Window + Total Internal Reflection!
        if (!gl_FrontFacing) {
          vec3 Ndown = -N;
          float cosUp = max(dot(Ndown, V), 0.0);
          float snell = smoothstep(0.56, 0.74, cosUp);
          vec3 refrDir = normalize(-V + N * 0.24);
          if (dot(refrDir, up) < 0.02) refrDir = normalize(refrDir + up * (0.02 - dot(refrDir, up)));
          vec3 refrSky = (uCamAltKm < 90.0)
            ? texture2D(uSkyViewLut, skyDirToUv(refrDir, uCamUp, uSunDir)).rgb
            : skyMs * 0.55;
          float sunGlow = pow(max(dot(-V, uSunDir), 0.0), 24.0) * 3.2 + pow(max(dot(-V, uSunDir), 0.0), 4.0) * 0.32;
          vec3 windowCol = (refrSky * vec3(0.62, 0.92, 1.0) + sunIrrad * sunGlow * vec3(0.68, 0.96, 1.0) * cShadow)
                         * (0.20 + 0.80 * dayAmt);
          vec3 tirCol = mix(vec3(0.006, 0.045, 0.078), vec3(0.026, 0.145, 0.195), clamp(0.5 + waveCrest * 1.8, 0.0, 1.0))
                      * (sunIrrad * max(sunH, 0.05) * 0.45 + max(skyMs * 0.35, vec3(0.002, 0.005, 0.010)) * dayAmt);
          vec3 underSurf = mix(tirCol, windowCol, snell);
          gl_FragColor = vec4(max(underSurf, vec3(0.0)), 1.0);
          return;
        }

        vec3 waterCol = bodyAlbedo * (sunIrrad * ndl * cShadow + max(skyMs * 0.50, vec3(0.002, 0.004, 0.009)) * (0.06 + 0.94 * dayAmt));

        // Sunlit Wave-Crest Subsurface Scattering (luminous emerald-turquoise glow when backlit!)
        float backScatter = pow(clamp(dot(V, -uSunDir + N * 0.45), 0.0, 1.0), 3.0);
        float sss = clamp(waveCrest * 1.4, 0.0, 1.0) * (0.35 + 0.65 * backScatter) * (midW * 0.6 + nearW * 0.4);
        waterCol += vec3(0.035, 0.30, 0.26) * sss * sunIrrad * cShadow * 0.85;

        // Physical Fresnel Sky + Sunlit Cloud Reflection
        float ndv = max(dot(N, V), 0.0);
        float fres = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
        vec3 R = reflect(-V, N);
        float rUp = dot(R, up);
        if (rUp < 0.02) R = normalize(R + up * (0.02 - rUp));

        vec3 skyRef;
        if (uCamAltKm < 90.0) {
          skyRef = texture2D(uSkyViewLut, skyDirToUv(R, uCamUp, uSunDir)).rgb * 0.78;
          // Subtle reflection of bright sunlit clouds in the water
          float windU = uCloudTime * 2.2e-6;
          vec3 refCloudDir = normalize(up + R * (2.2 / max(rUp, 0.15)) * (1.0 / ATMO_RE));
          float refCov = texture2D(uWeatherMap, cloudDirToWeatherUv(refCloudDir, windU)).r;
          float refCloudAmt = smoothstep(0.42, 0.76, refCov) * smoothstep(0.02, 0.22, rUp);
          vec3 refCloudCol = sunIrrad * 0.85 + skyMs * 0.45;
          skyRef = mix(skyRef, refCloudCol, refCloudAmt * 0.35);
        } else {
          skyRef = skyMs * 0.55 * (0.05 + 0.95 * dayAmt);
        }
        skyRef *= (0.48 + 0.52 * cShadow);

        // Sparkling Dual-Lobe GGX HDR Sun Glitter with Toksvig sub-pixel roughness filtering
        // Calm slicks (low windPatch) mirror the sky; windy patches scatter crisp sunlit chop!
        vec3 H = normalize(V + uSunDir);
        float ndh = max(dot(N, H), 0.0);
        float sunVis = smoothstep(-0.02, 0.10, sunH);

        float roughSharp = clamp(0.032 + unresolvedVar * 0.16 + windPatch * 0.045, 0.030, 0.24);
        float a1 = roughSharp * roughSharp; float a1_2 = a1 * a1;
        float d1 = ndh * ndh * (a1_2 - 1.0) + 1.0;
        float D1 = a1_2 / (ATMO_PI * d1 * d1 + 1e-5);

        float roughBroad = clamp(0.12 + unresolvedVar * 0.22 + windPatch * 0.08, 0.11, 0.38);
        float a2 = roughBroad * roughBroad; float a2_2 = a2 * a2;
        float d2 = ndh * ndh * (a2_2 - 1.0) + 1.0;
        float D2 = a2_2 / (ATMO_PI * d2 * d2 + 1e-5);

        float glint = min(D1 * fres * 0.28 + D2 * fres * 0.07, 18.0);
        vec3 specCol = sunIrrad * glint * cShadow * sunVis;

        // Calm glassy slicks reflect slightly brighter sky; wind-chop patches show richer deep-water tint
        float reflWeight = clamp(fres * mix(0.95, 0.78, windPatch), 0.0, 0.94);
        vec3 col = mix(waterCol, skyRef, reflWeight) + specCol;

        // Wind-Driven Open-Ocean Whitecaps strictly inside stronger wind-gust crests (organic scattered foam)
        if ((midW + nearW > 0.01) && vDepth > 3.0 && windPatch > 0.42) {
          float slopeMag = length(N - N0);
          float foamN = pNoise3Grad(detailP * (1.0 / 7.0) + vec3(uTime * 0.16, 0.0, -uTime * 0.12), 512.0).x;
          float gustFoam = smoothstep(0.42, 0.88, windPatch);
          float wc = smoothstep(0.28, 0.48, slopeMag + waveCrest * 0.34 + (foamN - 0.5) * 0.22)
                   * gustFoam * (0.45 * midW + 0.55 * nearW) * surfCalm;
          vec3 wcLit = vec3(0.86, 0.91, 0.94) * (sunIrrad * max(ndl, 0.18) * cShadow + skyMs * 0.55 * dayAmt);
          col = mix(col, wcLit, clamp(wc * 0.68, 0.0, 0.70));
        }

        // Multi-Band Animated Breaking Shoreline Surf & Lacy Coastal Foam (depth < 6.5 m)
        float foamZone = (1.0 - smoothstep(0.2, 6.2, vDepth)) * smoothstep(0.0, 0.12, vDepth);
        if (foamZone > 0.001 && farW + midW + nearW > 0.01) {
          float fn1 = pNoise3Grad(detailP * (1.0 / 12.0) + vec3(uTime * 0.14, 0.0, -uTime * 0.10), 256.0).x;
          float fn2 = pNoise3Grad(detailP * (1.0 / 3.0)  + vec3(-uTime * 0.22, 0.0, uTime * 0.18), 1024.0).x;
          // Rolling parallel surf lines marching shoreward
          float wave1 = pow(0.5 + 0.5 * sin(vDepth * 2.4 - uTime * 2.1 + fn1 * 4.2), 2.5);
          float shoreEdge = 1.0 - smoothstep(0.0, 1.4, vDepth);
          float lacy = smoothstep(0.32, 0.74, fn2 * 0.6 + fn1 * 0.4);
          float foam = foamZone * clamp(shoreEdge * 0.95 + wave1 * lacy * 0.85, 0.0, 1.0);
          vec3 foamLit = vec3(0.88, 0.92, 0.95) * (sunIrrad * max(ndl, 0.20) * cShadow + skyMs * 0.58 * dayAmt);
          col = mix(col, foamLit, clamp(foam * 0.88, 0.0, 0.90));
        }

        // ---- Orbital NASA Blue Marble Cloud Shell + Parallax Shadows over Ocean (active ONLY above 140 km!) ----
        col = applyOrbitalClouds(col, up, uSunDir, sunH, uCamAltKm, uCloudTime, uCloudCover, sunIrrad, max(skyMs * 0.55, vec3(0.003, 0.005, 0.010)));

        if (uWire > 0.5) {
          col = mix(col, vec3(0.5, 0.85, 1.0), 0.35);
        }

        gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
      }
    `,
    side: THREE.DoubleSide,
    depthWrite: true,
  });
}

function urlStarSize(): number {
  const v = Number(new URLSearchParams(location.search).get('starsize') ?? '1.6');
  return Number.isFinite(v) && v > 0 ? Math.min(v, 64) : 1.6;
}

export function makeStars(count = 7500, radius = 6e8): THREE.Points {
  const rnd = (() => {
    let s = 0x9e3779b9;
    return () => {
      s |= 0; s = (s + 0x6d2b79f5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  })();
  const pos = new Float32Array(count * 3);
  const mag = new Float32Array(count);
  const col = new Float32Array(count * 3);
  const v = new THREE.Vector3();
  const bn = v.set(0.2, 0.95, 0.35).normalize().clone();
  let i = 0;
  let guard = 0;
  while (i < count && guard++ < count * 20) {
    const z = rnd() * 2 - 1;
    const phi = rnd() * Math.PI * 2;
    const r = Math.sqrt(1 - z * z);
    v.set(r * Math.cos(phi), z, r * Math.sin(phi));
    const bandAng = Math.asin(Math.min(Math.abs(v.dot(bn)), 1));
    const weight = 1 + 3.2 * Math.exp(-(bandAng * bandAng) / (0.17 * 0.17));
    if (rnd() > weight / 4.2) continue;
    v.multiplyScalar(radius);
    pos[i * 3] = v.x;
    pos[i * 3 + 1] = v.y;
    pos[i * 3 + 2] = v.z;
    const m = Math.pow(rnd(), 3.8);
    mag[i] = m;
    const t = rnd();
    let cr = 1, cg = 1, cb = 1;
    if (t < 0.12) { cr = 0.68; cg = 0.80; cb = 1.0; }
    else if (t < 0.55) { cr = 1.0; cg = 0.98; cb = 0.95; }
    else if (t < 0.80) { cr = 1.0; cg = 0.92; cb = 0.78; }
    else if (t < 0.94) { cr = 1.0; cg = 0.80; cb = 0.60; }
    else { cr = 1.0; cg = 0.70; cb = 0.54; }
    col[i * 3] = cr;
    col[i * 3 + 1] = cg;
    col[i * 3 + 2] = cb;
    i++;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aMag', new THREE.BufferAttribute(mag, 1));
  g.setAttribute('aCol', new THREE.BufferAttribute(col, 3));
  const m = new THREE.ShaderMaterial({
    uniforms: { uSize: { value: urlStarSize() } },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      #include <common>
      uniform float uSize;
      attribute float aMag;
      attribute vec3 aCol;
      varying float vMag;
      varying vec3 vCol;
      void main() {
        vMag = aMag;
        vCol = aCol;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = uSize * (0.8 + 2.8 * aMag * aMag);
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vMag;
      varying vec3 vCol;
      void main() {
        vec2 d = gl_PointCoord * 2.0 - 1.0;
        float fall = 1.0 - smoothstep(0.45, 1.0, length(d));
        float b = 0.14 + 2.6 * vMag * vMag;
        gl_FragColor = vec4(vCol * b * fall, 1.0);
      }
    `,
  });
  const pts = new THREE.Points(g, m);
  pts.frustumCulled = false;
  pts.renderOrder = -10;
  return pts;
}

export function makeSunDisc(distance = 1e9): THREE.Mesh {
  const angR = 0.00465;
  const halfRad = angR * 6;
  const size = halfRad * distance;
  const g = new THREE.PlaneGeometry(size * 2, size * 2);
  const m = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv * 2.0 - 1.0;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        float r = length(vUv);
        float edge = 1.0 / 6.0;
        float disk = 1.0 - smoothstep(edge - 0.015, edge + 0.015, r);
        float glare = exp(-r * 6.5) * 0.55;
        float a = disk * 38.0 + glare * 4.2;
        if (a <= 0.001) discard;
        vec3 col = mix(vec3(1.0, 0.99, 0.95), vec3(1.0, 0.86, 0.60), smoothstep(0.0, edge * 1.5, r));
        gl_FragColor = vec4(col * a, 1.0);
      }
    `,
  });
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.renderOrder = -5;
  return mesh;
}
