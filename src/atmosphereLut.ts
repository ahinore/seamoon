import * as THREE from 'three';

/**
 * Physical Sky Atmosphere LUT System (Hillaire 2020 / UE5 Sky Atmosphere).
 *
 * Precomputes:
 *  1. Transmittance LUT (256x64, HalfFloat) — once at startup (Rayleigh + Mie + Ozone)
 *  2. Multi-Scattering LUT (32x32, HalfFloat) — once at startup (isotropic 2nd+ order scatter)
 *  3. Sky-View LUT (192x108, HalfFloat) — updated cheaply per frame while inside atmosphere
 *
 * All LUT calculations use KILOMETERS (R_E = 6371 km, R_A = 6471 km) and
 * perpendicular-vector sphere intersections so there is zero float32
 * catastrophic cancellation at any altitude from 2 m beach to 400,000 km lunar orbit.
 */

export const ATMO_PLANET_R_KM = 6371.0;
export const ATMO_TOP_KM = 100.0;
export const ATMO_OUTER_R_KM = ATMO_PLANET_R_KM + ATMO_TOP_KM;
export const ATMOSPHERE_TOP = ATMO_TOP_KM * 1000.0; // meters (exported for flight.ts compatibility)

/** Shared GLSL constants, density profiles, safe sphere math, and LUT samplers. */
export const atmosphereCommonGLSL = /* glsl */ `
const float ATMO_RE = ${ATMO_PLANET_R_KM.toFixed(1)};
const float ATMO_RA = ${ATMO_OUTER_R_KM.toFixed(1)};
const float ATMO_PI = 3.14159265359;

// Earth physical scattering & absorption coefficients (per km)
const vec3 ATMO_RAYLEIGH_S = vec3(5.802e-3, 13.558e-3, 33.100e-3);
const float ATMO_MIE_S = 3.996e-3;
const float ATMO_MIE_A = 4.400e-3;
const float ATMO_MIE_E = ATMO_MIE_S + ATMO_MIE_A;
const vec3 ATMO_OZONE_A = vec3(0.650e-3, 1.881e-3, 0.085e-3);
const float ATMO_HR = 8.0;
const float ATMO_HM = 1.2;
const float ATMO_MIE_G = 0.78;
const vec3 ATMO_GROUND_ALBEDO = vec3(0.16, 0.20, 0.25);

// Precision-safe ray-sphere intersection using perpendicular closest-approach vector.
// Works cleanly from 2 m AGL to 400,000 km lunar distance with zero float32 cancellation.
vec2 atmoRaySphere(vec3 ro, vec3 rd, float r) {
  float tMid = -dot(ro, rd);
  vec3 q = ro + rd * tMid;
  float qLen = length(q);
  float diff = r - qLen;
  if (diff < 0.0) return vec2(-1.0);
  float halfChord = sqrt(diff * (r + qLen));
  return vec2(tMid - halfChord, tMid + halfChord);
}

void atmoMedium(float hKm, out vec3 scatterR, out float scatterM, out vec3 extinction) {
  float h = max(hKm, 0.0);
  float dR = exp(-h / ATMO_HR);
  float dM = exp(-h / ATMO_HM);
  float dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  scatterR = ATMO_RAYLEIGH_S * dR;
  scatterM = ATMO_MIE_S * dM;
  extinction = scatterR + vec3(ATMO_MIE_E * dM) + ATMO_OZONE_A * dO;
}

float atmoPhaseR(float cosTheta) {
  return (3.0 / (16.0 * ATMO_PI)) * (1.0 + cosTheta * cosTheta);
}

float atmoPhaseM(float cosTheta, float g) {
  float g2 = g * g;
  float num = (1.0 - g2);
  float den = 4.0 * ATMO_PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5);
  return num / den;
}

// Bruneton / Hillaire transmittance LUT parameterization
vec2 atmoTransmittanceUv(float rKm, float mu) {
  float r = clamp(rKm, ATMO_RE, ATMO_RA);
  float H = sqrt(max(0.0, ATMO_RA * ATMO_RA - ATMO_RE * ATMO_RE));
  float rho = sqrt(max(0.0, r * r - ATMO_RE * ATMO_RE));
  float disc = max(0.0, r * r * (mu * mu - 1.0) + ATMO_RA * ATMO_RA);
  float d = max(0.0, -r * mu + sqrt(disc));
  float dMin = ATMO_RA - r;
  float dMax = rho + H;
  float u = clamp((d - dMin) / max(dMax - dMin, 1e-5), 0.0, 1.0);
  float v = clamp(rho / max(H, 1e-5), 0.0, 1.0);
  return vec2(u, v);
}

vec3 sampleTransmittance(sampler2D tLut, float rKm, float mu) {
  return texture2D(tLut, atmoTransmittanceUv(rKm, mu)).rgb;
}

vec3 sampleMultiScatter(sampler2D msLut, float rKm, float muSun) {
  vec2 uv = vec2(
    clamp(muSun * 0.5 + 0.5, 0.0, 1.0),
    clamp((rKm - ATMO_RE) / (ATMO_RA - ATMO_RE), 0.0, 1.0)
  );
  return texture2D(msLut, uv).rgb;
}

// Non-linear elevation mapping for Sky-View LUT (concentrates resolution on horizon)
vec2 skyDirToUv(vec3 dir, vec3 up, vec3 sunDir) {
  float elev = asin(clamp(dot(dir, up), -1.0, 1.0));
  vec3 sunProj = sunDir - up * dot(sunDir, up);
  float spLen = length(sunProj);
  vec3 fwdH = spLen > 1e-4 ? sunProj / spLen
                           : normalize(cross(abs(up.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), up));
  vec3 rightH = cross(up, fwdH);
  vec3 dProj = dir - up * dot(dir, up);
  float ax = dot(dProj, fwdH);
  float ay = dot(dProj, rightH);
  // Guard atan(0, 0) at exact zenith/nadir (undefined/NaN in GLSL ES 3.00!)
  float azim = (abs(ax) + abs(ay) > 1e-6) ? atan(ay, ax) : 0.0;
  float u = azim / (2.0 * ATMO_PI) + 0.5;
  float sgn = elev >= 0.0 ? 1.0 : -1.0;
  float v = 0.5 + 0.5 * sgn * sqrt(abs(elev) / (0.5 * ATMO_PI));
  return vec2(fract(u), clamp(v, 0.002, 0.998));
}

// Integrate single + multi-scattered radiance along [tStart, tEnd] inside atmosphere.
// Used for both Space-to-Earth limb/surface AND Aerial Perspective over terrain/sea/clouds.
vec3 integrateAtmosphere(
  sampler2D tLut,
  sampler2D msLut,
  vec3 roKm,
  vec3 rd,
  float tMaxKm,
  vec3 sunDir,
  float sunIntensity,
  int numSteps,
  out vec3 outTransmittance
) {
  outTransmittance = vec3(1.0);
  vec2 tAtmo = atmoRaySphere(roKm, rd, ATMO_RA);
  if (tAtmo.y <= 0.0) return vec3(0.0);

  float tStart = max(tAtmo.x, 0.0);
  float tEnd = min(tAtmo.y, tMaxKm);

  // Stop at planet surface if no closer scene geometry was provided
  vec2 tPlanet = atmoRaySphere(roKm, rd, ATMO_RE);
  if (tPlanet.x > 0.0 && tPlanet.x < tEnd) {
    tEnd = tPlanet.x;
  }
  if (tEnd <= tStart) return vec3(0.0);

  float cosTheta = dot(rd, sunDir);
  float phR = atmoPhaseR(cosTheta);
  float phM = atmoPhaseM(cosTheta, ATMO_MIE_G);

  vec3 lum = vec3(0.0);
  vec3 trans = vec3(1.0);
  float span = tEnd - tStart;

  // Quadratic step distribution concentrates samples closer to camera / denser low air
  float tPrev = 0.0;
  for (int i = 1; i <= 32; i++) {
    if (i > numSteps) break;
    float s = float(i) / float(numSteps);
    float tCurr = span * (0.3 * s + 0.7 * s * s);
    float dt = tCurr - tPrev;
    float tMid = tStart + 0.5 * (tPrev + tCurr);
    tPrev = tCurr;

    vec3 p = roKm + rd * tMid;
    float r = length(p);
    vec3 upP = p / max(r, 1e-4);
    float hKm = r - ATMO_RE;

    vec3 scatR;
    float scatM;
    vec3 ext;
    atmoMedium(hKm, scatR, scatM, ext);

    float muSun = dot(upP, sunDir);
    // Planet shadow test for direct sunlight
    vec2 tSunPlanet = atmoRaySphere(p, sunDir, ATMO_RE - 0.05);
    float shadow = (tSunPlanet.x > 0.0) ? 0.0 : 1.0;

    vec3 transSun = sampleTransmittance(tLut, r, muSun);
    vec3 ms = sampleMultiScatter(msLut, r, muSun);

    vec3 singleScat = (scatR * phR + vec3(scatM * phM)) * transSun * shadow;
    vec3 multiScat = (scatR + vec3(scatM)) * ms;
    vec3 S = (singleScat + multiScat) * sunIntensity;

    // Exact analytical step integration (Hillaire 2020 eq. 10)
    vec3 stepTrans = exp(-ext * dt);
    vec3 SInt = (S - S * stepTrans) / max(ext, vec3(1e-7));
    lum += trans * SInt;
    trans *= stepTrans;
  }

  outTransmittance = trans;
  return lum;
}
`;

const FULLSCREEN_VS = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const TRANSMITTANCE_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  ${atmosphereCommonGLSL}

  void main() {
    float H = sqrt(max(0.0, ATMO_RA * ATMO_RA - ATMO_RE * ATMO_RE));
    float rho = H * vUv.y;
    float r = sqrt(rho * rho + ATMO_RE * ATMO_RE);
    float dMin = ATMO_RA - r;
    float dMax = rho + H;
    float d = dMin + vUv.x * (dMax - dMin);
    float mu = (d <= 1e-5) ? 1.0 : (H * H - rho * rho - d * d) / (2.0 * r * d);
    mu = clamp(mu, -1.0, 1.0);

    vec3 ro = vec3(0.0, r, 0.0);
    vec3 rd = vec3(sqrt(max(0.0, 1.0 - mu * mu)), mu, 0.0);

    vec2 tAtmo = atmoRaySphere(ro, rd, ATMO_RA);
    float tEnd = max(tAtmo.y, 0.0);
    const int N = 40;
    float dt = tEnd / float(N);
    vec3 od = vec3(0.0);
    for (int i = 0; i < N; i++) {
      vec3 p = ro + rd * ((float(i) + 0.5) * dt);
      float h = length(p) - ATMO_RE;
      vec3 sR; float sM; vec3 ext;
      atmoMedium(h, sR, sM, ext);
      od += ext * dt;
    }
    gl_FragColor = vec4(exp(-od), 1.0);
  }
`;

const MULTISCATTER_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTransmittanceLut;
  ${atmosphereCommonGLSL}

  void main() {
    float muSun = clamp(vUv.x * 2.0 - 1.0, -1.0, 1.0);
    float r = mix(ATMO_RE + 0.02, ATMO_RA - 0.02, vUv.y);
    vec3 ro = vec3(0.0, r, 0.0);
    vec3 sunDir = vec3(sqrt(max(0.0, 1.0 - muSun * muSun)), muSun, 0.0);

    const int DIRS = 64;
    const int STEPS = 20;
    const float GOLDEN_ANGLE = 2.39996323;
    float isoPhase = 1.0 / (4.0 * ATMO_PI);

    vec3 L2nd = vec3(0.0);
    vec3 fMs = vec3(0.0);

    for (int j = 0; j < DIRS; j++) {
      float z = 1.0 - (float(j) + 0.5) * (2.0 / float(DIRS));
      float rad = sqrt(max(0.0, 1.0 - z * z));
      float phi = float(j) * GOLDEN_ANGLE;
      vec3 rd = vec3(rad * cos(phi), z, rad * sin(phi));

      vec2 tAtmo = atmoRaySphere(ro, rd, ATMO_RA);
      vec2 tPlanet = atmoRaySphere(ro, rd, ATMO_RE);
      bool hitGround = tPlanet.x > 0.0;
      float tEnd = hitGround ? tPlanet.x : tAtmo.y;
      float dt = tEnd / float(STEPS);

      vec3 trans = vec3(1.0);
      vec3 lum = vec3(0.0);
      vec3 fStep = vec3(0.0);

      for (int i = 0; i < STEPS; i++) {
        vec3 p = ro + rd * ((float(i) + 0.5) * dt);
        float rp = length(p);
        vec3 upP = p / rp;
        vec3 sR; float sM; vec3 ext;
        atmoMedium(rp - ATMO_RE, sR, sM, ext);
        vec3 scat = sR + vec3(sM);

        float muS = dot(upP, sunDir);
        vec2 tSunG = atmoRaySphere(p, sunDir, ATMO_RE);
        float shadow = (tSunG.x > 0.0) ? 0.0 : 1.0;
        vec3 tSun = sampleTransmittance(uTransmittanceLut, rp, muS);

        vec3 stepTrans = exp(-ext * dt);
        vec3 S = scat * isoPhase * tSun * shadow;
        vec3 SInt = (S - S * stepTrans) / max(ext, vec3(1e-7));
        vec3 fInt = (scat - scat * stepTrans) / max(ext, vec3(1e-7));

        lum += trans * SInt;
        fStep += trans * fInt;
        trans *= stepTrans;
      }

      if (hitGround) {
        vec3 pG = ro + rd * tEnd;
        vec3 upG = normalize(pG);
        float ndl = max(dot(upG, sunDir), 0.0);
        vec3 tSunG = sampleTransmittance(uTransmittanceLut, ATMO_RE, dot(upG, sunDir));
        lum += trans * (ATMO_GROUND_ALBEDO / ATMO_PI) * tSunG * ndl;
      }

      float dOmega = (4.0 * ATMO_PI) / float(DIRS);
      L2nd += lum * dOmega * isoPhase;
      fMs += fStep * dOmega * isoPhase;
    }

    vec3 psi = L2nd / max(vec3(1.0) - fMs, vec3(0.05));
    gl_FragColor = vec4(psi, 1.0);
  }
`;

const SKYVIEW_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTransmittanceLut;
  uniform sampler2D uMultiScatterLut;
  uniform float uCamAltKm;
  uniform float uSunZenithCos;
  uniform float uSunIntensity;
  ${atmosphereCommonGLSL}

  void main() {
    float azim = (vUv.x - 0.5) * 2.0 * ATMO_PI;
    float v = vUv.y;
    float adjV = (v < 0.5)
      ? -pow(1.0 - 2.0 * v, 2.0)
      :  pow(2.0 * v - 1.0, 2.0);
    float elev = adjV * (0.5 * ATMO_PI);

    float cosE = cos(elev);
    vec3 rd = vec3(cosE * cos(azim), sin(elev), cosE * sin(azim));
    vec3 ro = vec3(0.0, ATMO_RE + max(uCamAltKm, 0.002), 0.0);
    vec3 sunDir = vec3(sqrt(max(0.0, 1.0 - uSunZenithCos * uSunZenithCos)), uSunZenithCos, 0.0);

    vec3 trans;
    vec3 col = integrateAtmosphere(
      uTransmittanceLut,
      uMultiScatterLut,
      ro,
      rd,
      1e6,
      sunDir,
      uSunIntensity,
      28,
      trans
    );
    gl_FragColor = vec4(col, 1.0);
  }
`;

export class AtmosphereLUTs {
  readonly transmittanceRT: THREE.WebGLRenderTarget;
  readonly multiScatterRT: THREE.WebGLRenderTarget;
  readonly skyViewRT: THREE.WebGLRenderTarget;

  private readonly quadScene: THREE.Scene;
  private readonly quadCam: THREE.OrthographicCamera;
  private readonly quadMesh: THREE.Mesh;
  private readonly skyViewMat: THREE.ShaderMaterial;

  private lastCamAltKm = -999;
  private lastSunCos = -999;
  readonly sunIntensity = 18.0;

  constructor(renderer: THREE.WebGLRenderer) {
    const rtOpts = (wrapS: THREE.Wrapping): THREE.RenderTargetOptions => ({
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      wrapS,
      wrapT: THREE.ClampToEdgeWrapping,
      depthBuffer: false,
      stencilBuffer: false,
    });

    this.transmittanceRT = new THREE.WebGLRenderTarget(256, 64, rtOpts(THREE.ClampToEdgeWrapping));
    this.multiScatterRT = new THREE.WebGLRenderTarget(32, 32, rtOpts(THREE.ClampToEdgeWrapping));
    this.skyViewRT = new THREE.WebGLRenderTarget(192, 108, rtOpts(THREE.RepeatWrapping));

    this.quadScene = new THREE.Scene();
    this.quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const geo = new THREE.PlaneGeometry(2, 2);

    const tMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_VS,
      fragmentShader: TRANSMITTANCE_FS,
      depthTest: false,
      depthWrite: false,
    });
    const msMat = new THREE.ShaderMaterial({
      uniforms: {
        uTransmittanceLut: { value: this.transmittanceRT.texture },
      },
      vertexShader: FULLSCREEN_VS,
      fragmentShader: MULTISCATTER_FS,
      depthTest: false,
      depthWrite: false,
    });
    this.skyViewMat = new THREE.ShaderMaterial({
      uniforms: {
        uTransmittanceLut: { value: this.transmittanceRT.texture },
        uMultiScatterLut: { value: this.multiScatterRT.texture },
        uCamAltKm: { value: 0.01 },
        uSunZenithCos: { value: 0.5 },
        uSunIntensity: { value: this.sunIntensity },
      },
      vertexShader: FULLSCREEN_VS,
      fragmentShader: SKYVIEW_FS,
      depthTest: false,
      depthWrite: false,
    });

    this.quadMesh = new THREE.Mesh(geo, tMat);
    this.quadMesh.frustumCulled = false;
    this.quadScene.add(this.quadMesh);

    // Precompute Transmittance + Multi-Scattering once at startup
    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;

    this.quadMesh.material = tMat;
    renderer.setRenderTarget(this.transmittanceRT);
    renderer.render(this.quadScene, this.quadCam);

    this.quadMesh.material = msMat;
    renderer.setRenderTarget(this.multiScatterRT);
    renderer.render(this.quadScene, this.quadCam);

    this.quadMesh.material = this.skyViewMat;
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;

    tMat.dispose();
    msMat.dispose();
  }

  /**
   * Update the Sky-View LUT when inside or near Earth's atmosphere (< 120 km).
   * Skipped automatically when camera is in deep space or parameters barely moved.
   */
  updateSkyView(renderer: THREE.WebGLRenderer, camAltMeters: number, sunZenithCos: number): void {
    const camAltKm = Math.max(camAltMeters * 0.001, 0.001);
    if (camAltKm > 120.0) return;

    // Avoid redundant re-renders when hovering stationary
    if (
      Math.abs(camAltKm - this.lastCamAltKm) < Math.max(0.002, camAltKm * 0.003) &&
      Math.abs(sunZenithCos - this.lastSunCos) < 1e-4
    ) {
      return;
    }
    this.lastCamAltKm = camAltKm;
    this.lastSunCos = sunZenithCos;

    this.skyViewMat.uniforms.uCamAltKm.value = camAltKm;
    this.skyViewMat.uniforms.uSunZenithCos.value = sunZenithCos;

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    this.quadMesh.material = this.skyViewMat;
    renderer.setRenderTarget(this.skyViewRT);
    renderer.render(this.quadScene, this.quadCam);
    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;
  }

  dispose(): void {
    this.transmittanceRT.dispose();
    this.multiScatterRT.dispose();
    this.skyViewRT.dispose();
    this.skyViewMat.dispose();
    this.quadMesh.geometry.dispose();
  }
}
