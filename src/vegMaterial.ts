import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL } from './atmosphereLut';
import { cloudShadowMapGLSL } from './clouds';
import type { SurfaceEnvUniforms } from './materials';

/**
 * Physical Vegetation Material (Linear HDR output when bound to RendererPipeline).
 *
 * Integrates:
 *  - Per-instance color tint (USE_INSTANCING_COLOR) + per-vertex aCol & aHeightNorm
 *  - Correct inverse-transpose normal transform under non-uniform instance scale
 *  - Ground-contact AO + backlit foliage translucency
 *  - Shared physical sun transmittance & multi-scatter sky ambient (AtmosphereLUTs)
 *  - Shared 1-tap Weather Map cloud shadow (matches terrain directly beneath trees!)
 *  - Clean night-side fade (zero glowing blue trees at night!)
 */
export function makeVegMaterial(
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
      uPlanetR: env?.uPlanetR ?? { value: 6_371_000 },
      uSunIntensity: env?.uSunIntensity ?? { value: 18.0 },
      uTransmittanceLut: env?.uTransmittanceLut ?? { value: null },
      uMultiScatterLut: env?.uMultiScatterLut ?? { value: null },
      uWeatherMap: env?.uWeatherMap ?? { value: null },
      uCloudTime: env?.uCloudTime ?? { value: 0 },
      uCloudCover: env?.uCloudCover ?? { value: 0.48 },
      uCloudShadow: env?.uCloudShadow ?? { value: 0 },
      uUseEnvLut: { value: env ? 1 : 0 },
      uToneMap: { value: 1 },
      uLinearOutput: { value: env ? 1 : 0 },
      uFadeStart: { value: 8000 },
      uFadeEnd: { value: 22000 },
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
      varying float vShrink;
      varying float vHeightNorm;

      void main() {
        vec3 pos = position;
        vec3 nrm = normal;
        float shrink = 1.0;
        #ifdef USE_INSTANCING
          vec3 iTrans = instanceMatrix[3].xyz;
          mat3 iLinear = mat3(instanceMatrix);
          vec3 baseWorld = (modelMatrix * vec4(iTrans, 1.0)).xyz;
          shrink = 1.0 - smoothstep(uFadeStart, uFadeEnd, distance(cameraPosition, baseWorld));
          pos = iTrans + iLinear * (pos * shrink);
          vec3 c0 = iLinear[0];
          vec3 c1 = iLinear[1];
          vec3 c2 = iLinear[2];
          float l0 = max(dot(c0, c0), 1e-8);
          float l1 = max(dot(c1, c1), 1e-8);
          float l2 = max(dot(c2, c2), 1e-8);
          nrm = c0 * (nrm.x / l0) + c1 * (nrm.y / l1) + c2 * (nrm.z / l2);
        #endif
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
      uniform sampler2D uWeatherMap;
      uniform float uCloudTime;
      uniform float uCloudCover;
      uniform float uCloudShadow;
      uniform float uUseEnvLut;
      uniform float uToneMap;
      uniform float uLinearOutput;

      varying vec3 vN;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying float vShrink;
      varying float vHeightNorm;

      ${atmosphereCommonGLSL}
      ${cloudShadowMapGLSL}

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

        vec3 N = normalize(vN);
        vec3 V = normalize(cameraPosition - vWorld);

        vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm) + (vWorld - uCamPos) * 0.001;
        float rKm = length(roKm);
        vec3 upN = (uUseEnvLut > 0.5) ? (roKm / max(rKm, 1e-4)) : normalize(vWorld + uOrigin);
        float sunH = dot(upN, uSunDir);
        float dayFade = smoothstep(-0.12, 0.08, sunH);

        float ndl = clamp((dot(N, uSunDir) + 0.22) / 1.22, 0.0, 1.0);
        float ao = mix(0.42, 1.0, smoothstep(0.0, 0.62, vHeightNorm));
        float backLight = pow(clamp(dot(-uSunDir, V), 0.0, 1.0), 3.0)
          * 0.35 * smoothstep(0.25, 0.85, vHeightNorm);

        vec3 col;
        if (uUseEnvLut > 0.5) {
          vec2 tSunPlanet = atmoRaySphere(roKm, uSunDir, ATMO_RE - 0.08);
          float planetLit = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;
          vec3 sunTrans = sampleTransmittance(uTransmittanceLut, rKm, sunH) * planetLit;
          vec3 sunIrrad = sunTrans * uSunIntensity * 0.165;

          float cShadow = (uCloudShadow > 0.5)
            ? evalCloudShadowMap(uWeatherMap, vWorld, uCamPos, uCamUp, uCamAltKm, uSunDir, uCloudTime, uCloudCover)
            : 1.0;

          vec3 skyMs = sampleMultiScatter(uMultiScatterLut, rKm, sunH) * uSunIntensity;
          vec3 skyFill = max(skyMs * 0.68, vec3(0.003, 0.004, 0.008));

          vec3 direct = vCol * (ndl + backLight) * sunIrrad * cShadow;
          vec3 ambient = vCol * skyFill * (0.55 + 0.45 * max(dot(N, upN), 0.0)) * (0.08 + 0.92 * dayFade);
          col = (direct + ambient) * ao;
        } else {
          vec3 sky = vec3(0.30, 0.34, 0.40);
          vec3 direct = vCol * (0.10 + 0.90 * ndl);
          vec3 ambient = vCol * sky * 0.55;
          col = ((direct + ambient * (1.0 - ndl) + vCol * backLight) * dayFade + vec3(0.008) * vCol) * ao;
        }

        if (uLinearOutput < 0.5) {
          float dist = distance(cameraPosition, vWorld);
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
