import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL } from './atmosphereLut';
import { cloudShadowMapGLSL } from './clouds';
import type { SurfaceEnvUniforms } from './materials';

/**
 * AAA Physical Architectural Building Material (Linear HDR output when bound to RendererPipeline).
 *
 * Procedural, scale-aware city facades for GPU-instanced skyscrapers & mid-rise blocks:
 *  - Real-world window grid: 3.6 m story height / 3.0 m bay width, independent of building scale
 *    (vBldgMeters carries per-axis meters so floor lines never stretch with the instance).
 *  - Ground-floor lobby glass band, per-floor slab lines, top parapet wall, rooftop gravel/HVAC.
 *  - Tinted glass panes with Fresnel Sky-View LUT reflection + GGX sun glint + interior depth.
 *  - Glass curtain-wall towers vs matte masonry mid-rise (height-driven), ground-contact AO.
 *  - Deterministic per-room night lighting (tungsten / warm office / cool white, HDR > 1.5 -> bloom).
 *  - Red aviation warning beacons on tall towers (vBldgSize.y > 90 m) at night.
 *  - Shared AtmosphereLUT sun/sky, 1-tap cloud shadow, street-canyon AO, distance shrink fade.
 */
export function makeBuildingMaterial(
  sunDir: { value: THREE.Vector3 },
  env?: SurfaceEnvUniforms,
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSunDir: env?.uSunDir ?? sunDir,
      uCamPos: env?.uCamPos ?? { value: new THREE.Vector3() },
      uOrigin: env?.uOrigin ?? { value: new THREE.Vector3() },
      uCamUp: env?.uCamUp ?? { value: new THREE.Vector3(0, 1, 0) },
      uCamAltKm: env?.uCamAltKm ?? { value: 0.05 },
      uPlanetR: env?.uPlanetR ?? { value: ATMO_PLANET_R_KM * 1000 },
      uSunIntensity: env?.uSunIntensity ?? { value: 18.0 },
      uTransmittanceLut: env?.uTransmittanceLut ?? { value: null },
      uMultiScatterLut: env?.uMultiScatterLut ?? { value: null },
      uSkyViewLut: env?.uSkyViewLut ?? { value: null },
      uWeatherMap: env?.uWeatherMap ?? { value: null },
      uCloudTime: env?.uCloudTime ?? { value: 0 },
      uCloudCover: env?.uCloudCover ?? { value: 0.52 },
      uCloudShadow: env?.uCloudShadow ?? { value: 0 },
      uTime: { value: 0 },
      uUseEnvLut: { value: env ? 1 : 0 },
      uToneMap: { value: 1 },
      uLinearOutput: { value: env ? 1 : 0 },
      uFadeStart: { value: 7000 },
      uFadeEnd: { value: 16000 },
    },
    vertexShader: /* glsl */ `
      #include <common>
      attribute vec3 aCol;
      attribute float aHeightNorm;
      uniform float uFadeStart;
      uniform float uFadeEnd;
      varying vec3 vN;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying vec3 vLocalPos;
      varying vec3 vLocalN;
      varying vec3 vBldgMeters;
      varying vec3 vBldgSize;
      varying float vHeightNorm;
      varying float vSeed;
      varying float vShrink;

      void main() {
        vec3 pos = position;
        vec3 nrm = normal;
        vec3 localN = normal;
        vec3 sz = vec3(1.0);
        vec3 trans = vec3(0.0);
        float shrink = 1.0;

        #ifdef USE_INSTANCING
          vec3 iTrans = instanceMatrix[3].xyz;
          mat3 iLinear = mat3(instanceMatrix);
          trans = iTrans;
          // Per-axis world size of this building (tile-local instanceMatrix scale)
          sz = vec3(length(iLinear[0]), length(iLinear[1]), length(iLinear[2]));
          vec3 baseWorld = (modelMatrix * vec4(iTrans, 1.0)).xyz;
          float dCam = distance(cameraPosition, baseWorld);
          shrink = 1.0 - smoothstep(uFadeStart, uFadeEnd, dCam);

          pos = iTrans + iLinear * pos;
          // Inverse-transpose normal transform for non-uniform scale
          float l0 = max(dot(iLinear[0], iLinear[0]), 1e-8);
          float l1 = max(dot(iLinear[1], iLinear[1]), 1e-8);
          float l2 = max(dot(iLinear[2], iLinear[2]), 1e-8);
          nrm = iLinear[0] * (nrm.x / l0)
              + iLinear[1] * (nrm.y / l1)
              + iLinear[2] * (nrm.z / l2);
        #else
          mat3 mLinear = mat3(modelMatrix);
          trans = modelMatrix[3].xyz;
          sz = vec3(length(mLinear[0]), length(mLinear[1]), length(mLinear[2]));
          float l0 = max(dot(mLinear[0], mLinear[0]), 1e-8);
          float l1 = max(dot(mLinear[1], mLinear[1]), 1e-8);
          float l2 = max(dot(mLinear[2], mLinear[2]), 1e-8);
          nrm = mLinear[0] * (nrm.x / l0)
              + mLinear[1] * (nrm.y / l1)
              + mLinear[2] * (nrm.z / l2);
        #endif

        // Real-world meters: window grid stays 3.6 m / 3.0 m regardless of building scale
        vBldgMeters = vec3(position.x * sz.x, position.y * sz.y, position.z * sz.z);
        vBldgSize = sz;
        vLocalPos = position;
        vLocalN = localN;
        vSeed = fract(dot(trans, vec3(0.0137, 0.0291, 0.0173)));
        vShrink = shrink;
        vCol = aCol;
        #ifdef USE_INSTANCING_COLOR
          vCol *= instanceColor;
        #endif
        vN = normalize(mat3(modelMatrix) * nrm);
        vWorld = (modelMatrix * vec4(pos, 1.0)).xyz;
        vHeightNorm = clamp(aHeightNorm, 0.0, 1.0);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      #include <common>
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      uniform vec3 uOrigin;
      uniform vec3 uCamUp;
      uniform float uCamAltKm;
      uniform float uSunIntensity;
      uniform sampler2D uTransmittanceLut;
      uniform sampler2D uMultiScatterLut;
      uniform sampler2D uSkyViewLut;
      uniform sampler2D uWeatherMap;
      uniform float uCloudTime;
      uniform float uCloudCover;
      uniform float uCloudShadow;
      uniform float uTime;
      uniform float uUseEnvLut;
      uniform float uToneMap;
      uniform float uLinearOutput;

      varying vec3 vN;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying vec3 vLocalPos;
      varying vec3 vLocalN;
      varying vec3 vBldgMeters;
      varying vec3 vBldgSize;
      varying float vHeightNorm;
      varying float vSeed;
      varying float vShrink;

      ${atmosphereCommonGLSL}
      ${cloudShadowMapGLSL}

      const float FLOOR_H = 3.6;   // meters per story
      const float BAY_W = 3.0;     // meters per window bay

      float bHash11(float p) {
        p = fract(p * 0.1031);
        p *= p + 33.33;
        p *= p + p;
        return fract(p);
      }

      float bHash21(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
      }

      float bNoise2(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        float a = bHash21(i);
        float b = bHash21(i + vec2(1.0, 0.0));
        float c = bHash21(i + vec2(0.0, 1.0));
        float d = bHash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
      }

      // Trowbridge-Reitz GGX NDF
      float bGGX(float ndh, float rough) {
        float a = max(rough * rough, 1e-4);
        float a2 = a * a;
        float d = ndh * ndh * (a2 - 1.0) + 1.0;
        return a2 / (ATMO_PI * d * d + 1e-6);
      }

      vec3 acesToneMap(vec3 x) {
        return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
      }

      vec3 linearToSrgb(vec3 c) {
        c = clamp(c, 0.0, 1.0);
        vec3 lo = c * 12.92;
        vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
        return mix(lo, hi, step(vec3(0.0031308), c));
      }

      void main() {
        if (vShrink <= 0.001) discard;

        vec3 N0 = normalize(vN);
        vec3 N = N0;
        vec3 V = normalize(cameraPosition - vWorld);
        float dist = distance(cameraPosition, vWorld);

        vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm) + (vWorld - uCamPos) * 0.001;
        float rKm = length(roKm);
        vec3 upN = (uUseEnvLut > 0.5) ? (roKm / max(rKm, 1e-4)) : normalize(vWorld + uOrigin);
        float sunH = dot(upN, uSunDir);
        float dayFade = smoothstep(-0.12, 0.08, sunH);
        float night = smoothstep(0.10, -0.06, sunH);
        float sunVis = smoothstep(-0.02, 0.10, sunH);

        // ---- Shared physical lighting ----
        vec3 sunIrrad;
        vec3 skyMs;
        float cShadow = 1.0;
        if (uUseEnvLut > 0.5) {
          vec2 tSunPlanet = atmoRaySphere(roKm, uSunDir, ATMO_RE - 0.08);
          float planetLit = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;
          vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
          sunIrrad = sunTrans * uSunIntensity * 0.165;
          cShadow = (uCloudShadow > 0.5)
            ? evalCloudShadowMap(uWeatherMap, vWorld, uCamPos, uCamUp, uCamAltKm, uSunDir, uCloudTime, uCloudCover)
            : 1.0;
          skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunIntensity;
        } else {
          sunIrrad = vec3(1.0) * uSunIntensity * 0.165 * dayFade;
          skyMs = vec3(0.30, 0.34, 0.40);
        }
        vec3 skyFill = max(skyMs * 0.62, vec3(0.003, 0.004, 0.008));

        // Street-canyon AO: dark at the base, opens up above ~35% of the building height
        float ao = mix(0.45, 1.0, smoothstep(0.0, 0.35, vHeightNorm));
        // Small-scale roughness/AO boost right at the street (dirt, splash-back)
        float streetAO = mix(0.62, 1.0, smoothstep(0.0, 12.0, vBldgMeters.y));
        // Ground-contact AO: a tight darkening in the first 5 m so every building
        // sits solidly on the pavement instead of looking pasted on.
        float contactAO = mix(0.50, 1.0, smoothstep(0.0, 5.0, vBldgMeters.y));
        // Glass curtain-wall towers vs matte masonry mid-rise, driven by the
        // instance's real-world height (towers 50..195 m, blocks 8..34 m).
        float glassFactor = smoothstep(38.0, 72.0, vBldgSize.y);
        float masonry = 1.0 - glassFactor;

        // ---- Roof vs wall split ----
        float isRoof = smoothstep(0.65, 0.85, abs(dot(N, upN)));

        // ---- Facade coordinate frame (real-world meters, per face) ----
        // Wall with |nx| > 0.5 runs along z; otherwise along x. Faces get independent bay phase.
        float faceSel = step(0.5, abs(vLocalN.x));
        float hcoord = mix(abs(vBldgMeters.x), abs(vBldgMeters.z), faceSel);
        float faceIdx = step(0.5, vLocalN.x) * 1.0
                      + step(0.5, -vLocalN.x) * 2.0
                      + step(0.5, vLocalN.z) * 3.0
                      + step(0.5, -vLocalN.z) * 4.0;

        float fx = (hcoord + faceIdx * 1.37 + vSeed * 11.0) / BAY_W;
        float fy = vBldgMeters.y / FLOOR_H;
        float floorIdx = floor(fy);
        float bayIdx = floor(fx);
        vec2 cell = fract(vec2(fx, fy));

        // Ground-floor lobby: taller, wider glass bays
        float lobby = 1.0 - step(0.5, floorIdx);
        float fxLobby = (hcoord + faceIdx * 2.11 + vSeed * 5.0) / 6.0;
        cell.x = mix(cell.x, fract(fxLobby), lobby);

        // Derivate-based AA: collapse to average coverage when the grid is sub-pixel
        vec2 fw = fwidth(vec2(fx, fy)) + 1e-4;
        float gridAA = clamp(1.0 - max(fw.x, fw.y) * 0.65, 0.0, 1.0);

        // Window aperture inside each cell (mullion frame around the pane)
        float mull = mix(0.17, 0.11, lobby);
        float wx = smoothstep(mull, mull + 0.035, cell.x)
                 * (1.0 - smoothstep(1.0 - mull - 0.035, 1.0 - mull, cell.x));
        float wyLo = mix(0.20, 0.05, lobby);
        float wyHi = mix(0.80, 0.95, lobby);
        float wy = smoothstep(wyLo, wyLo + 0.03, cell.y)
                 * (1.0 - smoothstep(wyHi - 0.03, wyHi, cell.y));
        float parapet = smoothstep(0.965, 0.99, vHeightNorm);
        float win = wx * wy * (1.0 - parapet) * (1.0 - isRoof);
        win = mix(0.52, win, gridAA);

        // Distance to the pane edge -> recessed frame shading (deeper reveals
        // on masonry blocks, tighter on flush curtain walls)
        float edge = min(min(cell.x, 1.0 - cell.x), min(cell.y, 1.0 - cell.y));
        float edgeAO = mix(0.70 - 0.14 * masonry, 1.0, smoothstep(0.0, 0.07, edge));

        // ---- Per-window deterministic variation ----
        float h1 = bHash21(vec2(bayIdx, floorIdx) + vSeed * 97.0);
        float h2 = bHash21(vec2(floorIdx, bayIdx) * 1.73 + vSeed * 31.0);

        // ---- Facade (concrete / granite / steel strips between windows) ----
        vec3 facade = vCol;
        float streak = bNoise2(vec2(hcoord * 0.85, vBldgMeters.y * 0.045) + vSeed * 19.0);
        float grime = bNoise2(vec2(hcoord * 3.1, vBldgMeters.y * 0.19) + vSeed * 43.0);
        facade *= 0.82 + 0.34 * streak;
        facade *= 0.93 + 0.14 * grime;
        // Matte masonry: brick / render grain instead of crisp curtain-wall panels
        float masonryGrain = bNoise2(vec2(hcoord * 2.1, vBldgMeters.y * 0.85) + vSeed * 7.0);
        facade *= mix(1.0, 0.92 + 0.16 * masonryGrain, masonry * 0.8);
        // Horizontal floor-slab shadow lines
        float slab = smoothstep(0.055, 0.0, abs(cell.y - 0.5) - 0.5 + 0.055);
        float slabLine = smoothstep(0.06, 0.0, min(cell.y, 1.0 - cell.y));
        facade *= 1.0 - 0.22 * slabLine;
        // Vertical mullion strips: crisp steel bands on glass towers, subtle on masonry
        float mullion = 1.0 - smoothstep(0.02, 0.09, min(cell.x, 1.0 - cell.x));
        facade *= 1.0 + (0.05 + 0.18 * glassFactor) * mullion;

        float ndl = max(dot(N, uSunDir), 0.0);
        vec3 facadeLit = facade * (
          sunIrrad * ndl * cShadow * 0.92
          + skyFill * (0.55 + 0.45 * max(dot(N, upN), 0.0)) * (0.06 + 0.94 * dayFade)
        ) * edgeAO * streetAO;

        // ---- Window glass: Fresnel sky-view reflection + GGX glint + interior depth ----
        vec3 glassTint = mix(vec3(0.052, 0.072, 0.092), vec3(0.088, 0.104, 0.096), h1);
        float ndv = clamp(dot(N, V), 0.0, 1.0);
        float fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
        vec3 R = reflect(-V, N);
        float rUp = dot(R, upN);
        if (rUp < 0.02) R = normalize(R + upN * (0.02 - rUp));

        vec3 skyRef;
        if (uUseEnvLut > 0.5 && uCamAltKm < 90.0) {
          skyRef = texture2D(uSkyViewLut, skyDirToUv(R, uCamUp, uSunDir)).rgb * 0.90;
        } else {
          skyRef = skyMs * 0.60 * (0.05 + 0.95 * dayFade);
        }
        skyRef *= (0.48 + 0.52 * cShadow);

        // Blinds / interior depth: some panes read darker with a soft diffuse body
        float blind = smoothstep(0.58, 0.92, h2);
        float blindStripe = 0.78 + 0.22 * sin(cell.y * 21.0 + h2 * 30.0);
        vec3 glassBody = glassTint * (skyFill * 0.55 * dayFade + sunIrrad * 0.05 * ndl) * (1.0 - 0.35 * blind);
        // Glass curtain walls mirror far more sky (high Fresnel); masonry windows
        // sit in deep reveals and read darker and flatter.
        vec3 glass = glassBody + skyRef * (fres * mix(0.55, 1.30, glassFactor)) * mix(1.0, blindStripe, blind);
        glass *= mix(0.62, 1.0, glassFactor);

        // Crisp GGX sun specular glint (glass pane)
        vec3 H = normalize(V + uSunDir);
        float ndh = max(dot(N, H), 0.0);
        float Fv = 0.04 + 0.96 * pow(1.0 - max(dot(H, V), 0.0), 5.0);
        float spec = min(bGGX(ndh, 0.075) * Fv * 0.22, 14.0) * sunVis * cShadow;
        glass += sunIrrad * spec * mix(0.45, 1.0, glassFactor);

        // ---- Twilight / night interior illumination (HDR, drives Kawase bloom) ----
        float occupancy = mix(0.45, 0.65, fract(vSeed * 3.71));
        float lit = step(h1, occupancy);
        // Skip the lobby band at night except a faint spill, and never light the parapet
        lit *= (1.0 - lobby * 0.75) * (1.0 - parapet);
        vec3 tungsten = vec3(2.40, 1.55, 0.72);  // residential amber
        vec3 office   = vec3(2.00, 1.95, 1.75);  // warm-white fluorescent
        vec3 cool     = vec3(1.30, 1.70, 2.20);  // cool-white / cyan
        float sel = bHash21(vec2(bayIdx * 3.1, floorIdx * 7.7) + vSeed * 53.0);
        vec3 wcol = (sel < 0.52) ? tungsten : ((sel < 0.86) ? office : cool);
        float bright = 0.55 + 0.85 * h2;
        // Soft vertical falloff inside the room + ceiling-biased glow
        float roomGrad = 0.55 + 0.65 * smoothstep(0.0, 1.0, cell.y);
        float flicker = 0.94 + 0.06 * sin(uTime * (1.1 + h1 * 2.3) + h1 * 41.0);
        vec3 emit = wcol * bright * roomGrad * flicker * 2.1 * lit * night;

        // Warm spill bleeding onto the facade around lit panes
        vec3 spill = wcol * 0.035 * lit * night * (0.4 + 0.6 * h2);

        vec3 wallCol = mix(facadeLit + spill, glass, win) * contactAO;

        // ---- Roof: weathered concrete / tar gravel + HVAC grid, darker, rough ----
        vec2 rp = vBldgMeters.xz + vSeed * 61.0;
        float gravel = bNoise2(rp * 0.85);
        float grain = bNoise2(rp * 4.3);
        vec3 roof = vCol * 0.30;
        roof *= 0.72 + 0.52 * gravel;
        roof *= 0.90 + 0.18 * grain;
        // Rooftop mechanical/HVAC block grid
        vec2 hv = abs(fract(vBldgMeters.xz / 6.0) - 0.5);
        float units = smoothstep(0.40, 0.34, max(hv.x, hv.y));
        float unitVar = bNoise2(floor(vBldgMeters.xz / 6.0) + vSeed * 23.0);
        roof = mix(roof, roof * 0.66 + vec3(0.018, 0.019, 0.021) * unitVar, units * 0.65);
        // Parapet lip catches a little more light than the roof deck
        float lip = smoothstep(0.86, 0.97, vHeightNorm) * (1.0 - smoothstep(0.97, 1.0, vHeightNorm));
        roof *= 1.0 + 0.18 * lip;

        float roofNdl = max(dot(N, uSunDir), 0.0);
        vec3 roofCol = roof * (
          sunIrrad * roofNdl * cShadow * 0.92
          + skyFill * (0.70 + 0.30 * roofNdl) * (0.06 + 0.94 * dayFade)
        ) * ao;

        // Red aviation warning beacons on tall towers (> 90 m) at night
        float tall = step(90.0, vBldgSize.y);
        float beaconBand = smoothstep(0.955, 0.985, vHeightNorm);
        float beaconRad = 1.0 - smoothstep(0.02, 0.10,
          length(vBldgMeters.xz) / max(min(vBldgSize.x, vBldgSize.z) * 0.5, 1.0));
        float pulse = 0.45 + 0.55 * pow(0.5 + 0.5 * sin(uTime * 2.4 + vSeed * 6.2831), 2.0);
        vec3 beacon = vec3(7.0, 0.42, 0.16) * pulse * tall * beaconBand * beaconRad * night;

        vec3 col = mix(wallCol, roofCol, isRoof) + beacon * isRoof;
        col *= ao;

        if (uLinearOutput < 0.5) {
          float fog = 1.0 - exp(-dist * 6e-5);
          vec3 fogCol = vec3(0.55, 0.65, 0.80) * dayFade + vec3(0.008);
          col = mix(col, fogCol, fog * 0.6);
          col = mix(col, acesToneMap(col), uToneMap);
          col = linearToSrgb(col);
        }
        gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
      }
    `,
  });
}
