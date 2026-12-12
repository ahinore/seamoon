import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL } from './atmosphereLut';
import { cloudShadowMapGLSL } from './clouds';
import type { SurfaceEnvUniforms } from './materials';

/**
 * AAA Physical Vegetation Material (Linear HDR output when bound to RendererPipeline).
 *
 * Upgrades:
 *  - Gentle procedural wind sway in vertex shader (quadratic by aHeightNorm, zero trunk slide)
 *  - Precision-safe fragment-level foliage micro-cluster mottling & normal perturbation (via uOriginMod)
 *  - Warm backlit canopy subsurface translucency (SSS) + subtle waxy leaf sheen
 *  - Ground-contact & interior canopy AO + shared physical AtmosphereLUT sun/sky & 1-tap cloud shadows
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
      uOriginMod: env?.uOriginMod ?? { value: new THREE.Vector3() },
      uCamUp: env?.uCamUp ?? { value: new THREE.Vector3(0, 1, 0) },
      uCamAltKm: env?.uCamAltKm ?? { value: 0.05 },
      uPlanetR: env?.uPlanetR ?? { value: 6_371_000 },
      uSunIntensity: env?.uSunIntensity ?? { value: 18.0 },
      uTransmittanceLut: env?.uTransmittanceLut ?? { value: null },
      uMultiScatterLut: env?.uMultiScatterLut ?? { value: null },
      uWeatherMap: env?.uWeatherMap ?? { value: null },
      uCloudTime: env?.uCloudTime ?? { value: 0 },
      uCloudCover: env?.uCloudCover ?? { value: 0.52 },
      uCloudShadow: env?.uCloudShadow ?? { value: 0 },
      uTime: { value: 0 },
      uUseEnvLut: { value: env ? 1 : 0 },
      uToneMap: { value: 1 },
      uLinearOutput: { value: env ? 1 : 0 },
      uFadeStart: { value: 3200 },
      uFadeEnd: { value: 7400 },
    },
    vertexShader: /* glsl */ `
      #include <common>
      attribute vec3 aCol;
      attribute float aHeightNorm;
      attribute float aFoliage;
      uniform float uFadeStart;
      uniform float uFadeEnd;
      uniform float uTime;
      varying vec3 vN;
      varying vec3 vCol;
      varying vec3 vWorld;
      varying float vShrink;
      varying float vHeightNorm;
      varying float vFoliage;
      varying float vAo;

      void main() {
        vec3 pos = position;
        vec3 nrm = normal;
        float shrink = 1.0;
        float hn = clamp(aHeightNorm, 0.0, 1.0);
        // 1 = leaf canopy, 0 = bark trunk / boulder. Missing attributes read
        // (0,0,0,1) in GLSL, so rocks (which never set aFoliage) get 0.
        float fol = clamp(aFoliage, 0.0, 1.0);
        // Canopy self-AO: lower/underside vertices sit in deep shade, the
        // sunlit upper crown opens up. Foliage gets an extra interior ramp so
        // each tree reads as a solid 3D volume instead of a flat silhouette.
        float aoV = mix(0.32, 1.04, smoothstep(0.0, 0.78, hn));
        aoV *= mix(1.0, mix(0.80, 1.0, smoothstep(0.05, 0.70, hn)), fol);
        vAo = aoV;
        vFoliage = fol;
        #ifdef USE_INSTANCING
          vec3 iTrans = instanceMatrix[3].xyz;
          mat3 iLinear = mat3(instanceMatrix);
          vec3 baseWorld = (modelMatrix * vec4(iTrans, 1.0)).xyz;
          float dCam = distance(cameraPosition, baseWorld);
          shrink = 1.0 - smoothstep(uFadeStart, uFadeEnd, dCam);

          // Gentle coastal breeze sway (fades out cleanly past 1.5 km)
          float swayFade = 1.0 - smoothstep(400.0, 1600.0, dCam);
          if (swayFade > 0.001 && hn > 0.15) {
            float phase = dot(iTrans, vec3(0.37, 0.21, 0.43)) + uTime * 1.65;
            float gust = sin(phase) * 0.65 + sin(phase * 2.3 + 1.1) * 0.35;
            float swayAmt = hn * hn * 0.045 * swayFade * gust;
            pos.x += swayAmt;
            pos.z += swayAmt * 0.55;
          }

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
        vHeightNorm = hn;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      #include <common>
      uniform vec3 uSunDir;
      uniform vec3 uCamPos;
      uniform vec3 uOrigin;
      uniform vec3 uOriginMod;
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
      varying float vFoliage;
      varying float vAo;

      ${atmosphereCommonGLSL}
      ${cloudShadowMapGLSL}

      float vHash13(vec3 p) {
        p = fract(p * 0.1031);
        p += dot(p, p.zyx + 31.32);
        return fract((p.x + p.y) * p.z);
      }

      vec4 vNoise3Grad(vec3 x, float period) {
        vec3 i = floor(x);
        vec3 f = fract(x);
        vec3 u = f * f * (3.0 - 2.0 * f);
        vec3 du = 6.0 * f * (1.0 - f);
        vec3 i0 = mod(i, period);
        vec3 i1 = mod(i + 1.0, period);
        float a = vHash13(vec3(i0.x, i0.y, i0.z));
        float b = vHash13(vec3(i1.x, i0.y, i0.z));
        float c = vHash13(vec3(i0.x, i1.y, i0.z));
        float d = vHash13(vec3(i1.x, i1.y, i0.z));
        float e = vHash13(vec3(i0.x, i0.y, i1.z));
        float f1 = vHash13(vec3(i1.x, i0.y, i1.z));
        float g = vHash13(vec3(i0.x, i1.y, i1.z));
        float h = vHash13(vec3(i1.x, i1.y, i1.z));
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
        vec3 V = normalize(cameraPosition - vWorld);
        float dist = distance(cameraPosition, vWorld);

        // Multi-scale foliage leaf-cluster bump & dappled shadow mottling (kills any low-poly read!)
        vec3 N = N0;
        vec3 baseCol = vCol;
        float wLeaf = 1.0 - smoothstep(250.0, 1800.0, dist);
        float wTwig = 1.0 - smoothstep(40.0, 320.0, dist);
        if (wLeaf > 0.001) {
          vec3 dp = vWorld + uOriginMod;
          vec4 lf1 = vNoise3Grad(dp * (1.0 / 2.2), 1860.0);
          vec4 lf2 = (wTwig > 0.001) ? vNoise3Grad(dp * (1.0 / 0.55), 7440.0) : vec4(0.5, 0.0, 0.0, 0.0);
          vec3 g = lf1.yzw * (0.72 * wLeaf) + lf2.yzw * (0.55 * wTwig);
          g -= N0 * dot(g, N0);
          N = normalize(N0 - g);
          float leafVar = (lf1.x - 0.5) * 0.42 * wLeaf + (lf2.x - 0.5) * 0.34 * wTwig;
          baseCol *= clamp(1.0 + leafVar, 0.58, 1.38);
        }

        vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm) + (vWorld - uCamPos) * 0.001;
        float rKm = length(roKm);
        vec3 upN = (uUseEnvLut > 0.5) ? (roKm / max(rKm, 1e-4)) : normalize(vWorld + uOrigin);
        float sunH = dot(upN, uSunDir);
        float dayFade = smoothstep(-0.12, 0.08, sunH);

        // Wrapped diffuse + canopy self-AO + warm sunlit canopy SSS translucency
        // Fade SSS & leaf sheen at low sunset angles and long distance so distant
        // silhouetted hillside trees never sparkle as yellow-green fireflies!
        // SSS / sheen are foliage-only (vFoliage = 0 on trunks and boulders).
        float ndl = clamp((dot(N, uSunDir) + 0.22) / 1.22, 0.0, 1.0);
        float nearSss = (1.0 - smoothstep(140.0, 1100.0, dist)) * smoothstep(0.06, 0.34, sunH);
        float backLight = pow(clamp(dot(-uSunDir, V), 0.0, 1.0), 3.0)
          * 0.46 * smoothstep(0.24, 0.85, vHeightNorm) * nearSss * vFoliage;
        // Subtle sunlit waxy leaf sheen (near range only)
        vec3 H = normalize(V + uSunDir);
        float sheen = pow(max(dot(N, H), 0.0), 20.0) * 0.08
          * smoothstep(0.30, 0.85, vHeightNorm) * (1.0 - smoothstep(80.0, 750.0, dist)) * smoothstep(0.04, 0.25, sunH) * vFoliage;
        float ao = vAo;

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
          vec3 skyFill = max(skyMs * 0.62, vec3(0.003, 0.004, 0.008));

          vec3 sssTint = vec3(1.15, 1.28, 0.62); // warm yellow-green sunlit leaf transmission
          vec3 direct = (baseCol * ndl + baseCol * sssTint * backLight + vec3(sheen)) * sunIrrad * cShadow;
          vec3 ambient = baseCol * skyFill * (0.48 + 0.52 * max(dot(N, upN), 0.0)) * (0.06 + 0.94 * dayFade);
          col = (direct + ambient) * ao;
        } else {
          vec3 sky = vec3(0.30, 0.34, 0.40);
          vec3 direct = baseCol * (0.10 + 0.90 * ndl);
          vec3 ambient = baseCol * sky * 0.55;
          col = ((direct + ambient * (1.0 - ndl) + baseCol * backLight) * dayFade + vec3(0.008) * baseCol) * ao;
        }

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
