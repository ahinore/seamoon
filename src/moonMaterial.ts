import * as THREE from 'three';

/**
 * Moon material (Linear HDR output for RendererPipeline).
 *
 * Upgrades:
 *  - Precision-safe 4096m-periodic micro-regolith bump normal & albedo grit (uOriginMod)
 *  - Lommel-Seeliger + Lambert dusty regolith reflectance + subtle opposition surge
 *  - Linear HDR output (unified ACES tonemapping applied in RendererPipeline)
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

      void main() {
        vec3 N0 = normalize(gl_FrontFacing ? vN : -vN);
        vec3 V = normalize(cameraPosition - vWorld);
        float dist = distance(cameraPosition, vWorld);

        // Micro-regolith normal & dust grit near surface (precision-safe via uOriginMod)
        vec3 N = N0;
        vec3 albedo = vCol;
        float wFine = 1.0 - smoothstep(800.0, 6000.0, dist);
        float wMic  = 1.0 - smoothstep(40.0, 400.0, dist);
        if (wFine > 0.001) {
          vec3 dp = vWorld + uOriginMod;
          vec4 n1 = mNoise3Grad(dp * (1.0 / 16.0), 256.0);
          vec4 n2 = wMic > 0.001 ? mNoise3Grad(dp * (1.0 / 2.0), 2048.0) : vec4(0.5, 0.0, 0.0, 0.0);
          vec3 g = n1.yzw * (0.42 * wFine) + n2.yzw * (0.35 * wMic);
          g -= N0 * dot(g, N0);
          N = normalize(N0 - g);
          albedo *= 1.0 + (n1.x - 0.5) * 0.22 * wFine + (n2.x - 0.5) * 0.16 * wMic;
        }

        // Rough lunar regolith (Lommel-Seeliger + Lambert blend: realistic dusty backscatter)
        float ndl = max(dot(N, uSunDir), 0.0);
        float ndv = max(dot(N, V), 0.05);
        float ls = (ndl / max(ndl + ndv, 0.08)) * 1.45;
        float diff = mix(ndl, ls, 0.42);
        float opp = pow(max(dot(V, uSunDir), 0.0), 6.0) * 0.18;

        // Linear HDR sunlit regolith + faint earthshine ambient
        vec3 col = albedo * (0.015 + (diff + opp * ndl) * 1.35) + vec3(0.008, 0.010, 0.014);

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
