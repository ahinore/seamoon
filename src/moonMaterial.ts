import * as THREE from 'three';

/**
 * Moon material (Linear HDR output for RendererPipeline).
 *
 * Upgrades:
 *  - Precision-safe 4096m-periodic micro-regolith bump normal & albedo grit (uOriginMod)
 *  - Multi-scale periodic 3D Voronoi micro-craters (32 m craterlets + 4 m pockmarks)
 *    with analytic bowl/rim height derivative -> tangent-plane normal perturbation,
 *    bright ejecta rims and cavity-AO bowl floors
 *  - 3-octave periodic micro-grit normals (16 m / 2.56 m / 0.4 m) + mineral micro-glint
 *  - Hapke / Lommel-Seeliger dusty regolith reflectance with a crisp vacuum terminator
 *    and a sharp opposition surge (backscatter)
 *  - Linear HDR output (unified AgX tonemapping applied in RendererPipeline)
 */
export function makeMoonMaterial(
  sunDir: { value: THREE.Vector3 },
  originMod?: { value: THREE.Vector3 },
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      uSunDir: sunDir,
      uOriginMod: originMod ?? { value: new THREE.Vector3() },
      uWire: { value: 0 },
      uLevelDebug: { value: 0 },
      uLampPos: { value: new THREE.Vector3(0, 0, 0) },
      uLampOn: { value: 0 },
    },
    vertexShader: /* glsl */ `
      #include <common>
      attribute vec3 center;
      attribute vec3 aGrid;
      attribute vec3 color;
      varying vec3 vN;
      varying vec3 vGrid;
      varying vec3 vCol;
      varying vec3 vWorld;
      void main() {
        vN = normalize(mat3(modelMatrix) * normal);
        vGrid = aGrid;
        vCol = color;
        vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform vec3 uSunDir;
      uniform vec3 uOriginMod;
      uniform float uWire;
      uniform float uLevelDebug;
      uniform vec3 uLampPos;
      uniform float uLampOn;
      varying vec3 vN;
      varying vec3 vGrid;
      varying vec3 vCol;
      varying vec3 vWorld;

      float mHash13(vec3 p) {
        p = fract(p * 0.1031);
        p += dot(p, p.zyx + 31.32);
        return fract((p.x + p.y) * p.z);
      }

      // 4096m-periodic value noise with analytic gradient.
      // Returns vec4(value in [0,1], dVal/dx, dVal/dy, dVal/dz).
      vec4 mNoise3Grad(vec3 x, float period) {
        vec3 i = floor(x);
        vec3 f = fract(x);
        vec3 u = f * f * (3.0 - 2.0 * f);
        vec3 du = 6.0 * f * (1.0 - f);
        vec3 i0 = mod(i, period);
        vec3 i1 = mod(i + 1.0, period);
        float a = mHash13(vec3(i0.x, i0.y, i0.z));
        float b = mHash13(vec3(i1.x, i0.y, i0.z));
        float c = mHash13(vec3(i0.x, i1.y, i0.z));
        float d = mHash13(vec3(i1.x, i1.y, i0.z));
        float e = mHash13(vec3(i0.x, i0.y, i1.z));
        float f1 = mHash13(vec3(i1.x, i0.y, i1.z));
        float g = mHash13(vec3(i0.x, i1.y, i1.z));
        float h = mHash13(vec3(i1.x, i1.y, i1.z));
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

      // Periodic 3D Voronoi distance field. Returns vec4(r, gradX, gradY, gradZ)
      // where r = distance to the nearest jittered feature point and grad = unit
      // radial direction. rnd = a stable per-cell random in [0,1] (crater size/depth).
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
              vec3 fp = cell + vec3(
                mHash13(cc),
                mHash13(cc + vec3(17.3, 9.1, 3.7)),
                mHash13(cc + vec3(41.7, 27.9, 13.1))
              );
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
        rnd = mHash13(mod(bc, period) + vec3(53.1, 11.7, 91.3));
        return vec4(r, bd / max(r, 1e-5));
      }

      // Crater height profile in cell units. Returns vec2(height, dHeight/dr).
      // Parabolic bowl (floor below zero) + raised rim ring, support to 1.4 R.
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

      // One octave of micro-craters. Returns the surface height gradient (slope,
      // dimensionless) in the tangent plane basis, plus cavity-AO and rim-glow masks.
      vec3 mCraterOctave(
        vec3 p, float period, float baseR, float depthK, float rimK,
        out float ao, out float rimGlow
      ) {
        float rnd;
        vec4 v = mVoroDist(p, period, rnd);
        float r = v.x;
        vec3 rad = v.yzw;
        float R = baseR * (0.45 + 0.85 * rnd);
        float D = R * depthK * (0.7 + 0.6 * fract(rnd * 7.13));
        float H = R * rimK;
        vec2 pr = mCraterProfile(r, R, D, H);

        // Bowl floor darkening (cavity AO), fades to zero at the rim.
        float t = clamp(r / max(R, 1e-5), 0.0, 1.0);
        ao = (r < R) ? -(1.0 - t * t) : 0.0;
        // Fresh bright rim ring + a fading ejecta halo outside it.
        float ring = exp(-pow((r - 1.18 * R) / (0.20 * R), 2.0));
        float halo = 0.30 * exp(-max(r - R, 0.0) / (0.6 * R));
        rimGlow = ring + halo;

        return rad * pr.y;
      }

      void main() {
        vec3 N0 = normalize(gl_FrontFacing ? vN : -vN);
        vec3 V = normalize(cameraPosition - vWorld);
        float dist = distance(cameraPosition, vWorld);

        // Precision-safe Moon-anchored periodic domain (uOriginMod = mod(origin - moonCenter, 4096)).
        vec3 dp = vWorld + uOriginMod;
        // Exact screen-space meters-per-pixel footprint (Nyquist anti-aliasing kills grazing shimmer!)
        float pxM = length(fwidth(dp));

        // ---- Multi-scale dusty regolith micro-grit (4 octaves: 64m -> 0.4m, AA-filtered) ----
        vec3 N = N0;
        vec3 albedo = vCol;
        float wMacro = (1.0 - smoothstep(16000.0, 140000.0, dist)) * smoothstep(32.0, 10.0, pxM);
        float wFine  = (1.0 - smoothstep(2500.0, 24000.0, dist))   * smoothstep(8.0,  2.5,  pxM);
        float wMic   = (1.0 - smoothstep(180.0, 2200.0, dist))     * smoothstep(1.3,  0.4,  pxM);
        float wUltra = (1.0 - smoothstep(12.0, 180.0, dist))       * smoothstep(0.22, 0.06, pxM);
        float sparkle = 0.0;
        if (wMacro > 0.001) {
          vec4 n64 = mNoise3Grad(dp * (1.0 / 64.0), 64.0);
          vec3 g = n64.yzw * (0.48 * wMacro);
          float grit = (n64.x - 0.5) * 0.24 * wMacro;
          if (wFine > 0.001) {
            vec4 n16 = mNoise3Grad(dp * (1.0 / 16.0), 256.0);
            g += n16.yzw * (0.52 * wFine);
            grit += (n16.x - 0.5) * 0.22 * wFine;
          }
          if (wMic > 0.001) {
            vec4 n25 = mNoise3Grad(dp * (1.0 / 2.56), 1600.0);
            g += n25.yzw * (0.42 * wMic);
            grit += (n25.x - 0.5) * 0.16 * wMic;
          }
          if (wUltra > 0.001) {
            vec4 n04 = mNoise3Grad(dp * (1.0 / 0.4), 10240.0);
            g += n04.yzw * (0.28 * wUltra);
            grit += (n04.x - 0.5) * 0.11 * wUltra;
            sparkle = pow(max(0.0, n04.x - 0.65) / 0.35, 6.0);
          }
          g -= N0 * dot(g, N0);
          N = normalize(N0 - g);
          albedo *= 1.0 + grit;
        }

        // ---- Multi-scale periodic micro-craters (3 octaves: 256m -> 32m -> 4m, AA-filtered) ----
        float wC256 = (1.0 - smoothstep(12000.0, 95000.0, dist)) * smoothstep(90.0, 24.0, pxM);
        float wC32  = (1.0 - smoothstep(1400.0, 12000.0, dist))  * smoothstep(11.0,  3.0, pxM);
        float wC4   = (1.0 - smoothstep(60.0, 650.0, dist))      * smoothstep(1.4,  0.35, pxM);
        float aoSum = 0.0;
        float rimSum = 0.0;
        vec3 gCrater = vec3(0.0);
        if (wC256 > 0.002) {
          float ao, rim;
          vec3 gc = mCraterOctave(dp * (1.0 / 256.0), 16.0, 0.36, 0.30, 0.065, ao, rim);
          gCrater += gc * (0.85 * wC256);
          aoSum += ao * 0.90 * wC256;
          rimSum += rim * 0.75 * wC256;
        }
        if (wC32 > 0.002) {
          float ao, rim;
          vec3 gc = mCraterOctave(dp * (1.0 / 32.0), 128.0, 0.34, 0.28, 0.060, ao, rim);
          gCrater += gc * (0.72 * wC32);
          aoSum += ao * wC32;
          rimSum += rim * wC32;
        }
        if (wC4 > 0.002) {
          float ao, rim;
          vec3 gc = mCraterOctave(dp * (1.0 / 4.0), 1024.0, 0.34, 0.30, 0.07, ao, rim);
          gCrater += gc * (0.58 * wC4);
          aoSum += ao * 0.8 * wC4;
          rimSum += rim * 0.8 * wC4;
        }
        if (abs(gCrater.x) + abs(gCrater.y) + abs(gCrater.z) > 1e-6) {
          gCrater -= N0 * dot(gCrater, N0);
          N = normalize(N - gCrater);
        }
        albedo *= clamp(1.0 + aoSum * 0.38 + rimSum * 0.34, 0.48, 1.60);

        // ---- Hapke / Lommel-Seeliger dusty lunar reflectance ----
        float ndlS = dot(N, uSunDir);
        float ndl = max(ndlS, 0.0);
        float ndv = max(dot(N, V), 0.05);
        float ls = (ndl / max(ndl + ndv, 0.08)) * 1.45;
        float diff = mix(ndl, ls, 0.34);
        // Vacuum terminator: razor-sharp Apollo shadow contrast
        diff *= smoothstep(-0.005, 0.045, ndlS);
        // Sharp opposition surge (backscatter brightening near full phase).
        float opp = pow(max(dot(V, uSunDir), 0.0), 10.0) * 0.28 * ndl;

        // Linear HDR sunlit regolith + subtle cool earthshine floor.
        vec3 col = albedo * (0.004 + (diff + opp) * 1.45) + vec3(0.002, 0.003, 0.006);

        // Subtle sunlit mineral micro-glint (roughness ~ 0.85 -> broad lobe).
        if (sparkle > 0.001) {
          float lobe = pow(max(dot(reflect(-uSunDir, N), V), 0.0), 8.0);
          col += vec3(1.0, 0.98, 0.94) * sparkle * lobe * wUltra * ndl * 0.5;
        }

        if (uLampOn > 0.001) {
          vec3 toLamp = uLampPos - vWorld;
          float d2 = max(dot(toLamp, toLamp), 4.0);
          float atten = min(uLampOn * 3.0e4 / d2, 30.0);
          float ndlLamp = clamp(dot(N, normalize(toLamp)), 0.0, 1.0);
          float near = smoothstep(1.5, 5.0, sqrt(d2));
          col += vec3(1.0, 0.96, 0.88) * (ndlLamp * atten * near) * albedo * 6.0;
        }

        if (uLevelDebug > 0.5) {
          float band = clamp((dist - 5000.0) / 40000.0, 0.0, 1.0);
          col = mix(vec3(1.0, 0.2, 0.1), vec3(0.1, 0.3, 1.0), band) * (0.3 + 0.7 * ndl);
        }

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
