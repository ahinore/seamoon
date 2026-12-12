import * as THREE from 'three';

/**
 * Procedural WebGL2 Cloud Textures (Nubis / Horizon Forbidden West / MSFS style).
 *
 * Generated 100% procedurally on the GPU at startup (zero external assets):
 *  1. shapeTex   (128^3 RGBA Data3DTexture): R = Perlin-Worley cauliflower base, GBA = 3-octave tileable Worley
 *  2. detailTex  (32^3  RGBA Data3DTexture): RGB = 3-octave high-freq tileable Worley erosion
 *  3. weatherRT  (1024x512 RGBA RenderTarget): seamless spherical weather map with swirling cyclones,
 *                frontal bands, ITCZ, and broken fair-weather cumulus fields:
 *                R = coverage, G = cloud type (stratus/cumulus/anvil), B = optical density, A = cirrus
 */

const QUAD_VS = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const TILEABLE_NOISE_GLSL = /* glsl */ `
  vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
  }

  float tilePerlin3(vec3 uvw, float freq) {
    vec3 p = uvw * freq;
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float res = 0.0;
    for (int dz = 0; dz <= 1; dz++) {
      for (int dy = 0; dy <= 1; dy++) {
        for (int dx = 0; dx <= 1; dx++) {
          vec3 off = vec3(float(dx), float(dy), float(dz));
          vec3 cell = mod(i + off, freq);
          vec3 grad = normalize(hash33(cell + freq * 13.7) * 2.0 - 1.0 + 1e-4);
          vec3 d = f - off;
          float w = mix(1.0 - u.x, u.x, float(dx))
                  * mix(1.0 - u.y, u.y, float(dy))
                  * mix(1.0 - u.z, u.z, float(dz));
          res += w * dot(grad, d);
        }
      }
    }
    return clamp(res * 0.95 + 0.5, 0.0, 1.0);
  }

  float tilePerlinFbm(vec3 uvw, float baseFreq) {
    float sum = 0.0;
    float amp = 0.5;
    float norm = 0.0;
    float f = baseFreq;
    for (int o = 0; o < 4; o++) {
      sum += amp * tilePerlin3(uvw, f);
      norm += amp;
      f *= 2.0;
      amp *= 0.5;
    }
    return sum / norm;
  }

  float tileWorley3(vec3 uvw, float freq) {
    vec3 p = uvw * freq;
    vec3 id = floor(p);
    vec3 f = fract(p);
    float minDist2 = 10.0;
    for (int dz = -1; dz <= 1; dz++) {
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          vec3 off = vec3(float(dx), float(dy), float(dz));
          vec3 cell = mod(id + off, freq);
          vec3 rnd = hash33(cell + freq * 7.31);
          vec3 diff = off + rnd - f;
          minDist2 = min(minDist2, dot(diff, diff));
        }
      }
    }
    return clamp(1.0 - sqrt(minDist2), 0.0, 1.0);
  }

  float remap(float v, float lo0, float hi0, float lo1, float hi1) {
    return lo1 + (v - lo0) / max(hi0 - lo0, 1e-5) * (hi1 - lo1);
  }
`;

// 128^3 base cloud shape packed into 2048x1024 2D atlas (16x8 slices of 128x128)
const SHAPE_ATLAS_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  ${TILEABLE_NOISE_GLSL}

  void main() {
    const float SIZE = 128.0;
    const float COLS = 16.0;
    const float ROWS = 8.0;
    vec2 px = floor(vUv * vec2(SIZE * COLS, SIZE * ROWS));
    vec2 sliceIdx = floor(px / SIZE);
    vec2 localPx = mod(px, SIZE);
    float z = sliceIdx.y * COLS + sliceIdx.x;
    vec3 uvw = (vec3(localPx, z) + 0.5) / SIZE;

    float perlin = tilePerlinFbm(uvw, 4.0);
    // Contrast-boosted Worley: crisp cell walls (photographic cauliflower
    // edges) instead of soft cotton puffs.
    float w0 = smoothstep(0.08, 0.90, tileWorley3(uvw, 4.0));
    float w1 = smoothstep(0.10, 0.92, tileWorley3(uvw, 8.0));
    float w2 = smoothstep(0.12, 0.94, tileWorley3(uvw, 16.0));
    float wFbm = w0 * 0.625 + w1 * 0.25 + w2 * 0.125;

    // Sculpted Perlin-Worley: crisp billowy cauliflower lobes with genuine empty pockets
    float pw = clamp(mix(perlin, wFbm, 0.62) * 1.26 - 0.13, 0.0, 1.0);
    gl_FragColor = vec4(pw, w0, w1, w2);
  }
`;

// 32^3 high-frequency detail erosion volume (256x128 2D atlas, 8x4 slices)
const DETAIL_ATLAS_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  ${TILEABLE_NOISE_GLSL}

  void main() {
    const float SIZE = 32.0;
    const float COLS = 8.0;
    const float ROWS = 4.0;
    vec2 px = floor(vUv * vec2(SIZE * COLS, SIZE * ROWS));
    vec2 sliceIdx = floor(px / SIZE);
    vec2 localPx = mod(px, SIZE);
    float z = sliceIdx.y * COLS + sliceIdx.x;
    vec3 uvw = (vec3(localPx, z) + 0.5) / SIZE;

    // Sharper high-frequency Worley (crisp photographic erosion, not mush)
    float w0 = smoothstep(0.06, 0.90, tileWorley3(uvw, 4.0));
    float w1 = smoothstep(0.08, 0.92, tileWorley3(uvw, 8.0));
    float w2 = smoothstep(0.10, 0.94, tileWorley3(uvw, 16.0));
    float p0 = smoothstep(0.12, 0.90, tilePerlin3(uvw, 6.0));
    gl_FragColor = vec4(w0, w1, w2, p0);
  }
`;

// Global spherical Weather Map (1024x512 equirectangular, 3D-evaluated -> zero polar seams)
// Produces iconic Blue Marble synoptic cyclones & frontal bands from orbit,
// AND lively broken cumulus fields across all habitable latitudes for surface flight.
const WEATHER_MAP_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;

  vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
  }

  float gnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float res = 0.0;
    for (int dz = 0; dz <= 1; dz++) {
      for (int dy = 0; dy <= 1; dy++) {
        for (int dx = 0; dx <= 1; dx++) {
          vec3 off = vec3(float(dx), float(dy), float(dz));
          vec3 g = normalize(hash33(i + off + 19.37) * 2.0 - 1.0 + 1e-4);
          float w = mix(1.0 - u.x, u.x, float(dx))
                  * mix(1.0 - u.y, u.y, float(dy))
                  * mix(1.0 - u.z, u.z, float(dz));
          res += w * dot(g, f - off);
        }
      }
    }
    return res * 0.9 + 0.5;
  }

  float fbm(vec3 p) {
    float s = 0.0;
    float a = 0.5;
    float n = 0.0;
    for (int i = 0; i < 5; i++) {
      s += a * gnoise(p);
      n += a;
      p = p * 2.07 + vec3(13.1, 7.7, 23.3);
      a *= 0.5;
    }
    return s / n;
  }

  // Tangential vortex rotation around a cyclone center on the unit sphere
  vec3 applyVortex(vec3 dir, vec3 center, float radius, float strength) {
    vec3 c = normalize(center);
    float d = length(dir - c);
    float falloff = exp(-(d * d) / (radius * radius));
    float angle = falloff * strength;
    float ca = cos(angle);
    float sa = sin(angle);
    // Rodrigues rotation around center axis
    return dir * ca + cross(c, dir) * sa + c * dot(c, dir) * (1.0 - ca);
  }

  void main() {
    const float PI = 3.14159265359;
    float lon = (vUv.x - 0.5) * 2.0 * PI;
    float lat = (vUv.y - 0.5) * PI;
    float cl = cos(lat);
    vec3 dir = vec3(cl * cos(lon), sin(lat), cl * sin(lon));

    // Iconic synoptic swirling cyclones (mid-latitude low-pressure spirals visible from orbit!)
    vec3 swirled = dir;
    swirled = applyVortex(swirled, vec3( 0.65,  0.55,  0.52), 0.36,  2.4);
    swirled = applyVortex(swirled, vec3(-0.55,  0.60,  0.58), 0.34,  2.2);
    swirled = applyVortex(swirled, vec3( 0.20, -0.58,  0.79), 0.38, -2.5);
    swirled = applyVortex(swirled, vec3(-0.72, -0.45, -0.52), 0.35, -2.3);
    swirled = applyVortex(swirled, vec3( 0.78,  0.32, -0.54), 0.32,  2.1);

    // Double-domain curl warp for natural atmospheric jet-stream filaments
    vec3 warp1 = vec3(
      fbm(swirled * 2.2 + vec3(3.1, 1.7, 9.2)) - 0.5,
      fbm(swirled * 2.2 + vec3(8.4, 5.2, 2.1)) - 0.5,
      fbm(swirled * 2.2 + vec3(1.9, 9.6, 6.3)) - 0.5
    );
    vec3 q = swirled + warp1 * 0.42;
    vec3 qBand = vec3(q.x * 0.78, q.y * 1.65, q.z * 0.78);

    float macro = fbm(qBand * 2.8 + vec3(4.2, 1.1, 7.8));
    float meso  = fbm(q * 8.5 + vec3(12.3, 4.5, 8.9));
    float fine  = fbm(dir * 22.0 + warp1 * 1.8 + vec3(2.1, 15.7, 3.4));

    // Earth climate bands: Equatorial ITCZ, mid-latitude storm tracks (gentle dry dip, never sterile!)
    float absLat = abs(lat);
    float itcz = 0.14 * exp(-pow(absLat / 0.16, 2.0));
    float drySub = -0.045 * exp(-pow((absLat - 0.45) / 0.18, 2.0));
    float stormTrack = 0.15 * exp(-pow((absLat - 0.88) / 0.32, 2.0));
    float climateBias = itcz + drySub + stormTrack;

    // Synoptic frontal systems: sharp high-contrast bands & clear ocean/continent windows
    float rawFront = macro * 0.54 + meso * 0.32 + fine * 0.14 + climateBias * 0.55;
    float frontCov = smoothstep(0.47, 0.62, rawFront);

    // Broken fair-weather cumulus streets (creates photogenic 3D puffs everywhere without overcasting)
    float cumField = meso * 0.48 + fine * 0.52;
    float fairCumulus = smoothstep(0.46, 0.60, cumField) * 0.72;

    float coverage = clamp(max(frontCov, fairCumulus), 0.0, 1.0);

    // Cloud type: 0.20 = stratocumulus, 0.55 = puffy cumulus, 1.0 = towering cumulonimbus anvil
    float conv = fbm(dir * 5.8 + warp1 * 0.9 + vec3(21.4, 3.3, 14.9));
    float cloudType = clamp(smoothstep(0.40, 0.63, conv + itcz * 0.45) * (0.45 + 0.55 * coverage), 0.22, 1.0);

    // Optical thickness / liquid water content
    float moisture = clamp(0.48 + 0.52 * smoothstep(0.36, 0.64, fbm(dir * 7.2 + vec3(9.1, 22.7, 5.4))), 0.0, 1.0);

    // High-altitude wispy cirrus: multi-layer wind-sheared streaks + delicate
    // filaments so the sky reads as low cumulus over high cirrus.
    vec3 qCirrus = vec3(q.x * 0.55, q.y * 2.2, q.z * 0.55);
    float c1 = fbm(qCirrus * 4.5 + vec3(31.2, 11.4, 7.9));
    float c2 = fbm(qCirrus * 13.0 + warp1 * 2.2);
    float cBase = smoothstep(0.50, 0.64, c1 * 0.60 + c2 * 0.40);

    // Long zonal streaks sheared by the latitude-varying jet flow, with fine
    // filamentary edges that catch the light like real cirrus.
    float shear = warp1.y * 3.4 + lat * 1.6;
    vec3 qStreak = vec3(q.x * 0.24 + shear * 0.10, q.y * 3.4, q.z * 0.24);
    float s1 = fbm(qStreak * 6.0 + vec3(41.7, 3.9, 17.2));
    float s2 = fbm(qStreak * 21.0 + warp1 * 2.6 + vec3(5.3, 28.1, 9.7));
    float streak = smoothstep(0.50, 0.62, s1 * 0.58 + s2 * 0.42);
    float filament = smoothstep(0.60, 0.74, s2) * streak;
    float cirrus = clamp(cBase * 0.82 + streak * 0.42 + filament * 0.30, 0.0, 1.0);

    gl_FragColor = vec4(coverage, cloudType, moisture, cirrus);
  }
`;

function unpackAtlasToData3D(
  renderer: THREE.WebGLRenderer,
  fs: string,
  size: number,
  cols: number,
  rows: number,
): THREE.Data3DTexture {
  const atlasW = size * cols;
  const atlasH = size * rows;
  const rt = new THREE.WebGLRenderTarget(atlasW, atlasH, {
    type: THREE.UnsignedByteType,
    format: THREE.RGBAFormat,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: false,
    stencilBuffer: false,
  });

  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const mat = new THREE.ShaderMaterial({
    vertexShader: QUAD_VS,
    fragmentShader: fs,
    depthTest: false,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
  scene.add(mesh);

  const prevTarget = renderer.getRenderTarget();
  const prevAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.setRenderTarget(rt);
  renderer.render(scene, cam);
  renderer.setRenderTarget(prevTarget);
  renderer.autoClear = prevAutoClear;

  const atlasPixels = new Uint8Array(atlasW * atlasH * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, atlasW, atlasH, atlasPixels);

  const volume = new Uint8Array(size * size * size * 4);
  const rowStride = atlasW * 4;
  const sliceRowBytes = size * 4;
  for (let z = 0; z < size; z++) {
    const sx = (z % cols) * size;
    const sy = Math.floor(z / cols) * size;
    const dstSliceOffset = z * size * size * 4;
    for (let y = 0; y < size; y++) {
      const srcOffset = (sy + y) * rowStride + sx * 4;
      const dstOffset = dstSliceOffset + y * sliceRowBytes;
      volume.set(atlasPixels.subarray(srcOffset, srcOffset + sliceRowBytes), dstOffset);
    }
  }

  rt.dispose();
  mat.dispose();
  mesh.geometry.dispose();

  const tex3d = new THREE.Data3DTexture(volume, size, size, size);
  tex3d.format = THREE.RGBAFormat;
  tex3d.type = THREE.UnsignedByteType;
  tex3d.minFilter = THREE.LinearFilter;
  tex3d.magFilter = THREE.LinearFilter;
  tex3d.wrapS = THREE.RepeatWrapping;
  tex3d.wrapT = THREE.RepeatWrapping;
  tex3d.wrapR = THREE.RepeatWrapping;
  tex3d.unpackAlignment = 1;
  tex3d.needsUpdate = true;
  return tex3d;
}

export class CloudTextures {
  readonly shapeTex: THREE.Data3DTexture;
  readonly detailTex: THREE.Data3DTexture;
  readonly weatherRT: THREE.WebGLRenderTarget;

  constructor(renderer: THREE.WebGLRenderer) {
    this.shapeTex = unpackAtlasToData3D(renderer, SHAPE_ATLAS_FS, 128, 16, 8);
    this.detailTex = unpackAtlasToData3D(renderer, DETAIL_ATLAS_FS, 32, 8, 4);

    this.weatherRT = new THREE.WebGLRenderTarget(1024, 512, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      wrapS: THREE.RepeatWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      depthBuffer: false,
      stencilBuffer: false,
    });

    const scene = new THREE.Scene();
    const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const mat = new THREE.ShaderMaterial({
      vertexShader: QUAD_VS,
      fragmentShader: WEATHER_MAP_FS,
      depthTest: false,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
    scene.add(mesh);

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(this.weatherRT);
    renderer.render(scene, cam);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;

    mat.dispose();
    mesh.geometry.dispose();
  }

  dispose(): void {
    this.shapeTex.dispose();
    this.detailTex.dispose();
    this.weatherRT.dispose();
  }
}
