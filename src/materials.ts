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
}

// 4096 m periodic 3D value noise with analytic spatial gradient (for micro-normals)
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
`;

/**
 * Earth Terrain Material (Linear HDR output for RendererPipeline).
 *
 * Features:
 *  - Continuous fragment-level biome splatting from per-vertex aBiome(h, slope, moisture, lat)
 *    with organic noise-perturbed transitions (zero triangular vertex-color staircase seams)
 *  - Sub-millimeter precision periodic micro-normals & albedo detail via uOriginMod
 *  - Biome-aware PBR roughness + GGX specular + Transmittance LUT sunlit tint
 *  - 1-tap Weather Map cloud shadow (replaces 11x gnoise3 per pixel)
 *  - Physically masked night-side city lights (land, lowland, gentle slope, non-polar)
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
      varying vec3 vN;
      varying vec3 vGrid;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying vec4 vBiome;
      void main() {
        vN = normalize(mat3(modelMatrix) * normal);
        vGrid = aGrid;
        vCol = color;
        vBiome = aBiome;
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
      uniform float uWire;
      uniform float uDetail;
      uniform vec3 uLampPos;
      uniform float uLampOn;

      varying vec3 vN;
      varying vec3 vGrid;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying vec4 vBiome;

      ${atmosphereCommonGLSL}
      ${cloudShadowMapGLSL}
      ${PERIODIC_NOISE_GLSL}

      void main() {
        vec3 N0 = normalize(vN);
        vec3 V = normalize(uCamPos - vWorld);
        float dist = distance(uCamPos, vWorld);

        // Safe planet-centered unit direction (km-scale, zero 6.37e6 cancellation)
        vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm) + (vWorld - uCamPos) * 0.001;
        float rKm = length(roKm);
        vec3 upN = roKm / max(rKm, 1e-4);

        // Per-vertex biome attributes interpolated smoothly across triangles
        float h = vBiome.x;
        float vSlope = vBiome.y;
        float moist = vBiome.z;
        float latRad = vBiome.w;
        // True fragment geometric slope from vertex normal vs local up
        float gSlope = clamp(1.0 - max(dot(N0, upN), 0.0), 0.0, 1.0);
        float slope = max(vSlope, sqrt(gSlope) * 1.15);

        // ---- Precision-safe 4096m-periodic procedural detail & micro-normals ----
        // detailP stays within ~6 km of origin -> 0.0005 m float32 precision!
        vec3 detailP = vWorld + uOriginMod;
        float wMid  = 1.0 - smoothstep(4000.0, 22000.0, dist);
        float wFine = 1.0 - smoothstep(450.0, 3200.0, dist);
        float wMicro = 1.0 - smoothstep(40.0, 320.0, dist);

        vec4 nMid  = vec4(0.5, 0.0, 0.0, 0.0);
        vec4 nFine = vec4(0.5, 0.0, 0.0, 0.0);
        vec4 nMic  = vec4(0.5, 0.0, 0.0, 0.0);
        if (uDetail > 0.5) {
          if (wMid > 0.001)  nMid  = pNoise3Grad(detailP * (1.0 / 64.0), 64.0);   // 64 m patches
          if (wFine > 0.001) nFine = pNoise3Grad(detailP * (1.0 / 16.0), 256.0);  // 16 m detail
          if (wMicro > 0.001) nMic = pNoise3Grad(detailP * (1.0 / 2.0), 2048.0);  // 2 m grit
        }
        float macroVar = (nMid.x - 0.5) * wMid + (nFine.x - 0.5) * 0.5 * wFine;

        // ---- Continuous Fragment Biome Splatting ----
        // Temperature & snowline (matches terrain.ts / scatter.ts)
        float latNorm = abs(latRad) / (0.5 * ATMO_PI);
        float temp = pow(latNorm, 1.35) * (3400.0 / 3000.0)
                   + (h / 6000.0) * 0.55
                   - moist * 0.06;
        float snowH = 3400.0 - temp * 3000.0 + macroVar * 160.0;

        // Biome palettes (linear RGB, realistic muted Earth albedos)
        vec3 colOceanFloor = mix(vec3(0.08, 0.22, 0.28), vec3(0.012, 0.04, 0.09), clamp(-h / 2500.0, 0.0, 1.0));
        vec3 colSandDry    = vec3(0.56, 0.49, 0.34);
        vec3 colSandWet    = vec3(0.28, 0.24, 0.16);
        vec3 colDesert     = mix(vec3(0.54, 0.44, 0.27), vec3(0.45, 0.36, 0.23), nMid.x);
        vec3 colGrass      = mix(vec3(0.14, 0.27, 0.09), vec3(0.22, 0.32, 0.11), nMid.x);
        vec3 colForest     = mix(vec3(0.055, 0.145, 0.045), vec3(0.09, 0.19, 0.065), nFine.x);
        vec3 colHighland   = mix(vec3(0.18, 0.23, 0.11), vec3(0.28, 0.25, 0.14), nMid.x);
        vec3 colTundra     = mix(vec3(0.26, 0.24, 0.17), vec3(0.20, 0.22, 0.15), moist * 0.5 + 0.5);
        // Stratified cliff rock (subtle horizontal geological strata)
        float strata = 0.85 + 0.15 * sin(h * 0.085 + nMid.x * 4.0);
        vec3 colRock       = mix(vec3(0.20, 0.19, 0.18), vec3(0.32, 0.29, 0.26), nFine.x) * strata;
        vec3 colSnow       = vec3(0.82, 0.86, 0.91);

        // Lowland biome blend: desert <-> grass <-> forest by moisture
        float wetT    = smoothstep(-0.32, 0.05, moist + macroVar * 0.14);
        float forestT = smoothstep(0.02, 0.42, moist + macroVar * 0.16);
        vec3 colLow = mix(colDesert, mix(colGrass, colForest, forestT), wetT);

        // Elevation bands: beach -> lowland -> highland -> tundra
        float wetBeachT = 1.0 - smoothstep(0.0, 2.8, h);
        vec3 colBeach = mix(colSandDry, colSandWet, wetBeachT);
        float beachMask = (1.0 - smoothstep(4.0, 18.0 + macroVar * 8.0, h)) * smoothstep(-3.0, 1.0, h) * (1.0 - smoothstep(0.25, 0.50, slope));
        float highMask  = smoothstep(480.0, 1150.0, h + macroVar * 120.0);
        float tundMask  = smoothstep(snowH * 0.50, snowH * 0.70, h);

        vec3 albedo = mix(colLow, colHighland, highMask);
        albedo = mix(albedo, colTundra, tundMask);
        albedo = mix(albedo, colBeach, beachMask);

        // Steep cliff rock & alpine rock band
        float rockBySlope = smoothstep(0.36, 0.64, slope + macroVar * 0.10);
        float rockByAlt   = smoothstep(snowH * 0.70, snowH * 0.92, h);
        float rockMask    = clamp(max(rockBySlope, rockByAlt), 0.0, 1.0);
        albedo = mix(albedo, colRock, rockMask);

        // Snow & polar ice: clings to flatter ledges even on high peaks
        float snowSlopeAllow = 1.0 - smoothstep(0.46, 0.78, slope);
        float snowMask = smoothstep(snowH - 140.0, snowH + 160.0, h) * snowSlopeAllow;
        // Polar ice caps cover even steeper slopes
        snowMask = max(snowMask, smoothstep(0.86, 0.95, latNorm));
        albedo = mix(albedo, colSnow, snowMask);

        // Ocean floor below sea level
        float landMask = smoothstep(-2.0, 1.5, h);
        albedo = mix(colOceanFloor, albedo, landMask);

        // Biome roughness & micro-normal bump amplitude
        float rough = mix(0.88, 0.78, rockMask);
        rough = mix(rough, mix(0.75, 0.20, wetBeachT), beachMask);
        rough = mix(rough, 0.36, snowMask);

        // Micro-albedo modulation (mottling + fine grain)
        if (uDetail > 0.5) {
          float mottling = (nFine.x - 0.5) * 0.22 * wFine + (nMic.x - 0.5) * 0.14 * wMicro;
          albedo *= (1.0 + mottling);
        }

        // ---- Analytic Procedural Micro-Normals (tangent-projected 3D gradient) ----
        vec3 N = N0;
        if (uDetail > 0.5 && (wFine > 0.001 || wMicro > 0.001)) {
          float bumpScale = mix(0.32, 0.78, rockMask);
          bumpScale = mix(bumpScale, 0.14, snowMask);
          bumpScale = mix(bumpScale, 0.16, beachMask);
          // Forest canopy stippling bump at mid-range
          float canopyBump = forestT * (1.0 - highMask) * (1.0 - rockMask) * (1.0 - beachMask) * 0.45;
          vec3 g = nFine.yzw * (0.35 * wFine * (bumpScale + canopyBump))
                 + nMic.yzw  * (0.28 * wMicro * bumpScale);
          // Project gradient onto surface tangent plane
          g -= N0 * dot(g, N0);
          N = normalize(N0 - g);
        }

        // ---- Physical Direct Sun + Sky Ambient + GGX Specular ----
        float sunH = dot(upN, uSunDir);
        vec2 tSunPlanet = atmoRaySphere(roKm, uSunDir, ATMO_RE - 0.08);
        float planetLit = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;
        vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
        vec3 sunIrrad = sunTrans * uSunIntensity * 0.115;

        float cShadow = (uCloudShadow > 0.5)
          ? evalCloudShadowMap(uWeatherMap, vWorld, uCamPos, uCamUp, uCamAltKm, uSunDir, uCloudTime, uCloudCover)
          : 1.0;

        float ndl = max(dot(N, uSunDir), 0.0);
        vec3 direct = albedo * ndl * sunIrrad * cShadow;

        // GGX microfacet specular (wet sand, snow sparkle, sunlit rock)
        vec3 H = normalize(V + uSunDir);
        float ndh = max(dot(N, H), 0.0);
        float ndv = max(dot(N, V), 0.001);
        float a = rough * rough;
        float a2 = a * a;
        float denom = ndh * ndh * (a2 - 1.0) + 1.0;
        float D = a2 / (ATMO_PI * denom * denom + 1e-5);
        float fres = 0.03 + 0.97 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
        float spec = (D * fres) / (4.0 * ndv * max(ndl, 0.05) + 0.25);
        spec = min(spec, 3.0);
        direct += vec3(spec) * sunIrrad * ndl * cShadow * 0.35;

        // Sky hemisphere ambient from Multi-Scatter LUT (automatically matches noon/sunset/night!)
        vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunIntensity;
        float dayAmt = smoothstep(-0.14, 0.14, sunH);
        vec3 skyFill = max(skyMs * 0.65, vec3(0.003, 0.004, 0.008));
        float hemi = 0.55 + 0.45 * max(dot(N, upN), 0.0);
        vec3 ambient = albedo * skyFill * hemi * (0.08 + 0.92 * dayAmt);

        vec3 col = direct + ambient;

        // ---- Night-side City Lights (masked to habitable lowland terrain only!) ----
        float night = smoothstep(0.04, -0.08, sunH);
        if (night > 0.001 && h > 3.0 && h < 1500.0 && slope < 0.28) {
          float habLat = exp(-pow((abs(latRad) - 0.52) / 0.45, 2.0));
          float habMoist = smoothstep(-0.42, -0.05, moist);
          float coastal = 0.55 + 0.65 * exp(-h / 260.0);
          vec3 cityP = upN * 14.0;
          float cl1 = pNoise3Grad(cityP, 64.0).x;
          float cl2 = pNoise3Grad(upN * 85.0 + vec3(7.3, 2.9, 5.1), 256.0).x;
          float pop = smoothstep(0.50, 0.74, cl1) * smoothstep(0.46, 0.70, cl2) * habLat * habMoist * coastal;
          if (pop > 0.002) {
            float sp = pNoise3Grad(upN * 900.0 + vec3(3.7, 9.1, 1.3), 2048.0).x;
            float spFine = pNoise3Grad(detailP * (1.0 / 32.0), 128.0).x;
            float lights = pop * smoothstep(0.52, 0.78, sp) * (0.55 + 0.45 * smoothstep(0.4, 0.8, spFine));
            col += vec3(1.8, 1.25, 0.62) * lights * night * (1.0 - snowMask);
          }
        }

        // ---- Lander Floodlight Pool (night landings) ----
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

        // Output pure LINEAR HDR (RendererPipeline applies Aerial Perspective + Clouds + ACES)
        gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
      }
    `,
  });
}

/**
 * Spherical Ocean Material (Linear HDR output for RendererPipeline).
 *
 * Features:
 *  - Precision-safe triplanar spherical wave normals using uOriginMod (exact 4096m wrap,
 *    zero equatorial/polar stretching, zero float32 quantization across rebases)
 *  - Multi-octave Gerstner-like swell + chop + capillary ripples with pixel-size LOD fade
 *  - Physical Sky-View LUT reflections (sunset glows naturally on waves!)
 *  - Transmittance-tinted GGX sun glint + 1-tap Weather Map cloud shadow
 *  - Depth-based Beer-Lambert shallow-to-deep absorption + animated shore foam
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
      uniform float uTime;
      uniform float uWire;

      varying vec3 vN;
      varying vec3 vWorld;
      varying float vDepth;
      varying float vPxPerM;

      ${atmosphereCommonGLSL}
      ${cloudShadowMapGLSL}
      ${PERIODIC_NOISE_GLSL}

      // 2D multi-wave slope evaluation with exact 4096 m integer-harmonic wavevectors
      // (100% seamless across uOriginMod rebases!)
      vec2 waveSlope2D(vec2 p, vec4 w) {
        const float KBASE = 6.28318530718 / 4096.0;
        vec2 k0 = vec2( 9.0,  4.0) * KBASE;    // ~416 m mega swell
        vec2 k1 = vec2(27.0, 17.0) * KBASE;    // ~128 m swell
        vec2 k2 = vec2(-79.0, 97.0) * KBASE;   // ~33 m chop
        vec2 k3 = vec2(211.0, -353.0) * KBASE; // ~10 m ripple
        vec2 k4 = vec2(-521.0, -409.0) * KBASE; // ~6 m capillary

        float p0 = dot(p, k0) + uTime * 0.42;
        float p1 = dot(p, k1) + uTime * 0.95;
        float p2 = dot(p, k2) + uTime * 1.75;
        float p3 = dot(p, k3) + uTime * 2.85;
        float p4 = dot(p, k4) + uTime * 3.90;

        vec2 s = vec2(0.0);
        s += k0 * (cos(p0) * 2.4 * w.x);
        s += k1 * (cos(p1) * 1.4 * w.y);
        s += k2 * (cos(p2) * 0.55 * w.z);
        s += k3 * (cos(p3) * 0.16 * w.w);
        s += k4 * (cos(p4) * 0.08 * w.w);
        return s;
      }

      // Spherical triplanar wave normal: uniform on equator, poles, and all longitudes!
      vec3 sphericalWaveNormal(vec3 N0, vec3 detailP, vec4 w, float noiseW) {
        vec3 bw = pow(abs(N0), vec3(4.0));
        bw /= max(bw.x + bw.y + bw.z, 1e-4);

        vec2 sXY = waveSlope2D(detailP.xy, w);
        vec2 sXZ = waveSlope2D(detailP.xz, w);
        vec2 sYZ = waveSlope2D(detailP.yz, w);

        vec3 g = vec3(sXY.x, sXY.y, 0.0) * bw.z
               + vec3(sXZ.x, 0.0, sXZ.y) * bw.y
               + vec3(0.0, sYZ.x, sYZ.y) * bw.x;

        if (noiseW > 0.001) {
          vec4 j1 = pNoise3Grad(detailP * (1.0 / 64.0) + vec3(uTime * 0.03, 0.0, -uTime * 0.02), 64.0);
          vec4 j2 = pNoise3Grad(detailP * (1.0 / 16.0) + vec3(-uTime * 0.05, uTime * 0.02, 0.0), 256.0);
          g += (j1.yzw * 0.45 + j2.yzw * 0.35) * noiseW;
        }

        g -= N0 * dot(g, N0);
        return normalize(N0 - g * 0.55);
      }

      void main() {
        vec3 V = normalize(uCamPos - vWorld);
        vec3 N0 = normalize(vN);

        vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm) + (vWorld - uCamPos) * 0.001;
        float rKm = length(roKm);
        vec3 up = roKm / max(rKm, 1e-4);
        vec3 detailP = vWorld + uOriginMod;

        // Per-octave LOD weights by screen pixel footprint
        float pxPerPatch = 1024.0 / max(vPxPerM, 1e-4);
        float nearW = smoothstep(18.0, 180.0, pxPerPatch);
        float midW  = smoothstep(2.5, 45.0, pxPerPatch);
        float farW  = smoothstep(0.6, 10.0, pxPerPatch);

        float surfCalm = clamp(vDepth / 18.0, 0.18, 1.0);
        vec4 wamp = vec4(
          farW * 0.85,
          farW * 0.70 + midW * 0.45,
          midW * 0.85,
          nearW * 0.95
        ) * surfCalm;

        float noiseW = (0.14 * farW + 0.18 * midW + 0.14 * nearW) * surfCalm;
        vec3 N = (dot(wamp, vec4(1.0)) + noiseW > 0.001)
          ? sphericalWaveNormal(N0, detailP, wamp, noiseW)
          : N0;

        float sunH = dot(up, uSunDir);
        vec2 tSunPlanet = atmoRaySphere(roKm, uSunDir, ATMO_RE - 0.08);
        float planetLit = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;
        vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
        vec3 sunIrrad = sunTrans * uSunIntensity * 0.115;

        float cShadow = (uCloudShadow > 0.5)
          ? evalCloudShadowMap(uWeatherMap, vWorld, uCamPos, uCamUp, uCamAltKm, uSunDir, uCloudTime, uCloudCover)
          : 1.0;

        // Deep-to-Shallow Water Body Color (Beer-Lambert absorption)
        vec3 shallowCol = vec3(0.055, 0.28, 0.29);
        vec3 deepCol    = vec3(0.005, 0.024, 0.058);
        float depthT = 1.0 - exp(-vDepth / 26.0);
        vec3 bodyAlbedo = mix(shallowCol, deepCol, depthT);

        float ndl = max(dot(N0, uSunDir), 0.0);
        vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunIntensity;
        float dayAmt = smoothstep(-0.14, 0.14, sunH);
        vec3 waterCol = bodyAlbedo * (sunIrrad * ndl * cShadow + max(skyMs * 0.55, vec3(0.002, 0.004, 0.008)) * (0.08 + 0.92 * dayAmt));

        // Physical Fresnel Sky Reflection from Sky-View LUT
        float ndv = max(dot(N, V), 0.0);
        float fres = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
        vec3 R = reflect(-V, N);
        float rUp = dot(R, up);
        if (rUp < 0.02) R = normalize(R + up * (0.02 - rUp));

        vec3 skyRef;
        if (uCamAltKm < 90.0) {
          skyRef = texture2D(uSkyViewLut, skyDirToUv(R, uCamUp, uSunDir)).rgb * 0.72;
        } else {
          skyRef = skyMs * 0.65 * (0.05 + 0.95 * dayAmt);
        }
        skyRef *= (0.45 + 0.55 * cShadow);

        // Crisp GGX Sun Glint
        vec3 H = normalize(V + uSunDir);
        float rough = mix(0.24, 0.055, nearW * 0.75 + midW * 0.25);
        float a = rough * rough;
        float a2 = a * a;
        float ndh = max(dot(N, H), 0.0);
        float denom = ndh * ndh * (a2 - 1.0) + 1.0;
        float D = a2 / (ATMO_PI * denom * denom + 1e-5);
        float glint = min(D * fres * 0.18, 12.0);
        vec3 specCol = sunIrrad * glint * cShadow * smoothstep(-0.02, 0.12, sunH);

        vec3 col = mix(waterCol, skyRef, fres * 0.85) + specCol;

        // Animated Coastal Surf Foam (near shore < 4.5 m depth)
        float foamBand = (1.0 - smoothstep(0.3, 4.2, vDepth)) * smoothstep(0.0, 0.15, vDepth);
        if (foamBand > 0.001 && nearW + midW > 0.01) {
          float fn = pNoise3Grad(detailP * (1.0 / 8.0) + vec3(uTime * 0.18, 0.0, -uTime * 0.14), 512.0).x;
          float wavePulse = 0.5 + 0.5 * sin(vDepth * 2.2 - uTime * 2.0 + fn * 3.5);
          float foam = foamBand * smoothstep(0.30, 0.72, fn * 0.75 + wavePulse * 0.35);
          vec3 foamLit = vec3(0.85, 0.88, 0.90) * (sunIrrad * max(ndl, 0.15) * cShadow + skyMs * 0.5 * dayAmt);
          col = mix(col, foamLit, clamp(foam * 0.85, 0.0, 0.85));
        }

        if (uWire > 0.5) {
          col = mix(col, vec3(0.5, 0.85, 1.0), 0.35);
        }

        gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
      }
    `,
    depthWrite: true,
  });
}

function urlStarSize(): number {
  const v = Number(new URLSearchParams(location.search).get('starsize') ?? '1.6');
  return Number.isFinite(v) && v > 0 ? Math.min(v, 64) : 1.6;
}

export function makeStars(count = 6000, radius = 6e8): THREE.Points {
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
    const weight = 1 + 2.8 * Math.exp(-(bandAng * bandAng) / (0.18 * 0.18));
    if (rnd() > weight / 3.8) continue;
    v.multiplyScalar(radius);
    pos[i * 3] = v.x;
    pos[i * 3 + 1] = v.y;
    pos[i * 3 + 2] = v.z;
    const m = Math.pow(rnd(), 4);
    mag[i] = m;
    const t = rnd();
    let cr = 1, cg = 1, cb = 1;
    if (t < 0.10) { cr = 0.72; cg = 0.82; cb = 1.0; }
    else if (t < 0.55) { cr = 1.0; cg = 0.98; cb = 0.95; }
    else if (t < 0.80) { cr = 1.0; cg = 0.93; cb = 0.80; }
    else if (t < 0.94) { cr = 1.0; cg = 0.82; cb = 0.62; }
    else { cr = 1.0; cg = 0.72; cb = 0.58; }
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
        gl_PointSize = uSize * (0.8 + 2.6 * aMag * aMag);
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vMag;
      varying vec3 vCol;
      void main() {
        vec2 d = gl_PointCoord * 2.0 - 1.0;
        float fall = 1.0 - smoothstep(0.55, 1.0, length(d));
        float b = 0.12 + 2.2 * vMag * vMag;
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
  const halfRad = angR * 5;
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
        float edge = 1.0 / 5.0;
        float disk = 1.0 - smoothstep(edge - 0.015, edge + 0.015, r);
        float glare = exp(-r * 7.5) * 0.45;
        float a = disk * 32.0 + glare * 3.5;
        if (a <= 0.001) discard;
        vec3 col = mix(vec3(1.0, 0.98, 0.94), vec3(1.0, 0.88, 0.65), smoothstep(0.0, edge * 1.4, r));
        gl_FragColor = vec4(col * a, 1.0);
      }
    `,
  });
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.renderOrder = -5;
  return mesh;
}
