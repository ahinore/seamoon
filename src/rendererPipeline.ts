import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL, AtmosphereLUTs } from './atmosphereLut';
import { VolumetricCloudPass } from './clouds';

/**
 * Unified Linear HDR Offscreen Rendering & Post-Process Composite Pipeline.
 *
 * Render flow per frame:
 *   1. Opaque + Sky Background (stars/sun) -> HalfFloat HDR RenderTarget + Float32 DepthTexture (Reversed-Z)
 *   2. Atmosphere Sky-View LUT update (192x108, skipped in deep space)
 *   3. Half-Res Depth-Aware Volumetric Clouds + Temporal Reprojection
 *   4. Fullscreen Composite:
 *        - Physical Sky (Sky-View LUT inside atmosphere / 24-step LUT-accelerated raymarch from space)
 *        - Physical Aerial Perspective over Terrain / Sea / Vegetation / Daytime Moon
 *        - Depth-aware Bilateral Upsampled Volumetric Clouds (premultiplied HDR blend)
 *        - Single Unified ACES Filmic Tonemapping + Exposure + sRGB Encoding
 */

const COMPOSITE_VS = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const COMPOSITE_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;

  uniform sampler2D uSceneColor;
  uniform sampler2D uDepthTex;
  uniform sampler2D uCloudTex;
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

  uniform vec3 uSunDir;
  uniform float uSunIntensity;
  uniform float uAtmoEnabled;
  uniform float uCloudsEnabled;
  uniform float uToneMap;
  uniform float uExposure;
  uniform vec2 uCloudTexelSize;

  ${atmosphereCommonGLSL}

  float readLinearDistKm(vec2 uv, vec3 rd, out bool isSky) {
    float d = texture2D(uDepthTex, uv).r;
    isSky = (uReversedZ > 0.5) ? (d <= 1e-7) : (d >= 1.0 - 1e-7);
    if (isSky) return 1e9;
    float viewZ = (uReversedZ > 0.5)
      ? (uNear * uFar) / max(uNear + d * (uFar - uNear), 1e-7)
      : (uNear * uFar) / max(uFar - d * (uFar - uNear), 1e-7);
    float cosRay = max(dot(rd, uCamFwd), 1e-4);
    return (viewZ / cosRay) * 0.001;
  }

  // ACES Filmic Tonemapping (Narkowicz fitted curve)
  vec3 acesFilm(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
  }

  // Exact IEC 61966-2-1 linear -> sRGB transfer
  vec3 linearToSrgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
  }

  // Depth-aware bilateral upsampling of half-resolution clouds (prevents halos around mountains)
  vec4 sampleCloudsBilateral(vec2 uv, float centerDistKm, vec3 rd) {
    vec2 ts = uCloudTexelSize;
    vec2 offs[4];
    offs[0] = vec2(-0.5, -0.5) * ts;
    offs[1] = vec2( 0.5, -0.5) * ts;
    offs[2] = vec2(-0.5,  0.5) * ts;
    offs[3] = vec2( 0.5,  0.5) * ts;

    vec4 sum = vec4(0.0);
    float wSum = 0.0;
    for (int i = 0; i < 4; i++) {
      vec2 suv = clamp(uv + offs[i], vec2(0.001), vec2(0.999));
      bool sSky;
      float sDist = readLinearDistKm(suv, rd, sSky);
      float relDiff = abs(sDist - centerDistKm) / max(min(sDist, centerDistKm), 0.5);
      float w = exp(-relDiff * 18.0) + 1e-4;
      sum += texture2D(uCloudTex, suv) * w;
      wSum += w;
    }
    return sum / max(wSum, 1e-4);
  }

  void main() {
    vec2 ndc = vUv * 2.0 - 1.0;
    vec3 rd = normalize(
      uCamFwd
      + uCamRight * (ndc.x * uTanHalfFov * uAspect)
      + uCamUpVec * (ndc.y * uTanHalfFov)
    );

    vec3 col = texture2D(uSceneColor, vUv).rgb;
    bool isSky;
    float tSceneKm = readLinearDistKm(vUv, rd, isSky);

    // Safe planet-centered ray origin in km
    vec3 roKm = uCamUp * (ATMO_RE + uCamAltKm);

    if (uAtmoEnabled > 0.5) {
      if (isSky) {
        // Sky / deep space pixel: attenuate stars & sun disc by atmosphere transmittance,
        // then add physical sky scattering (Sky-View LUT inside atmosphere, raymarch from space)
        vec2 tAtmo = atmoRaySphere(roKm, rd, ATMO_RA);
        if (tAtmo.y > 0.0) {
          if (uCamAltKm < 90.0) {
            // Fast 1-tap Sky-View LUT lookup
            vec3 skyLum = texture2D(uSkyViewLut, skyDirToUv(rd, uCamUp, uSunDir)).rgb;
            vec2 tPlanet = atmoRaySphere(roKm, rd, ATMO_RE);
            vec3 trans = (tPlanet.x > 0.0)
              ? vec3(0.0)
              : sampleTransmittance(uTransmittanceLut, ATMO_RE + max(uCamAltKm, 0.002), dot(rd, uCamUp));
            // Suppress faint background stars in bright daytime sky while preserving the HDR sun disc
            float skyLuma = dot(skyLum, vec3(0.2126, 0.7152, 0.0722));
            float isSunDisc = smoothstep(2.5, 5.0, max(col.r, max(col.g, col.b)));
            float bgVis = mix(exp(-skyLuma * 24.0), 1.0, isSunDisc);
            col = col * trans * bgVis + skyLum;
          } else {
            // Space / high-altitude view: direct LUT-accelerated limb raymarch
            vec3 trans;
            vec3 skyLum = integrateAtmosphere(
              uTransmittanceLut,
              uMultiScatterLut,
              roKm,
              rd,
              1e7,
              uSunDir,
              uSunIntensity,
              24,
              trans
            );
            col = col * trans + skyLum;
          }
        }
      } else {
        // Scene geometry (Earth terrain/sea/trees, OR distant Moon through Earth's sky):
        // Apply exact Aerial Perspective over [tAtmoEnter, min(tAtmoExit, tSceneKm)]
        vec3 atmoT;
        vec3 atmoIn = integrateAtmosphere(
          uTransmittanceLut,
          uMultiScatterLut,
          roKm,
          rd,
          tSceneKm,
          uSunDir,
          uSunIntensity,
          12,
          atmoT
        );
        col = col * atmoT + atmoIn;
      }
    }

    // Premultiplied HDR volumetric cloud composite (with depth-aware bilateral upsampling)
    if (uCloudsEnabled > 0.5) {
      vec4 cloud = sampleCloudsBilateral(vUv, tSceneKm, rd);
      float cloudTrans = clamp(1.0 - cloud.a, 0.0, 1.0);
      col = col * cloudTrans + cloud.rgb;
    }

    // Unified exposure + ACES Filmic tonemapping + sRGB output (done ONCE for the entire frame)
    col *= uExposure;
    if (uToneMap > 0.5) {
      col = acesFilm(col);
    } else {
      col = clamp(col, 0.0, 1.0);
    }
    col = linearToSrgb(col);
    gl_FragColor = vec4(col, 1.0);
  }
`;

export class RendererPipeline {
  readonly atmoLuts: AtmosphereLUTs;
  readonly cloudPass: VolumetricCloudPass;
  readonly sceneRT: THREE.WebGLRenderTarget;

  private readonly compositeScene: THREE.Scene;
  private readonly compositeCam: THREE.OrthographicCamera;
  private readonly compositeMat: THREE.ShaderMaterial;

  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _up = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3();

  atmoEnabled = true;
  cloudsEnabled = true;
  toneMapEnabled = true;
  exposure = 1.0;

  constructor(renderer: THREE.WebGLRenderer, width: number, height: number) {
    const w = Math.max(1, width);
    const h = Math.max(1, height);

    const depthTex = new THREE.DepthTexture(w, h);
    depthTex.format = THREE.DepthFormat;
    depthTex.type = THREE.FloatType;
    depthTex.minFilter = THREE.NearestFilter;
    depthTex.magFilter = THREE.NearestFilter;

    this.sceneRT = new THREE.WebGLRenderTarget(w, h, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      stencilBuffer: false,
      depthTexture: depthTex,
    });

    this.atmoLuts = new AtmosphereLUTs(renderer);
    this.cloudPass = new VolumetricCloudPass(renderer, this.atmoLuts, w, h);

    this.compositeScene = new THREE.Scene();
    this.compositeCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    this.compositeMat = new THREE.ShaderMaterial({
      uniforms: {
        uSceneColor: { value: this.sceneRT.texture },
        uDepthTex: { value: this.sceneRT.depthTexture },
        uCloudTex: { value: this.cloudPass.currentTexture },
        uTransmittanceLut: { value: this.atmoLuts.transmittanceRT.texture },
        uMultiScatterLut: { value: this.atmoLuts.multiScatterRT.texture },
        uSkyViewLut: { value: this.atmoLuts.skyViewRT.texture },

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

        uSunDir: { value: new THREE.Vector3(0.1, 0.35, 0.93).normalize() },
        uSunIntensity: { value: this.atmoLuts.sunIntensity },
        uAtmoEnabled: { value: 1.0 },
        uCloudsEnabled: { value: 1.0 },
        uToneMap: { value: 1.0 },
        uExposure: { value: 1.0 },
        uCloudTexelSize: { value: new THREE.Vector2(2 / w, 2 / h) },
      },
      vertexShader: COMPOSITE_VS,
      fragmentShader: COMPOSITE_FS,
      depthTest: false,
      depthWrite: false,
    });

    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.compositeMat);
    mesh.frustumCulled = false;
    this.compositeScene.add(mesh);
  }

  resize(width: number, height: number): void {
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    this.sceneRT.setSize(w, h);
    this.cloudPass.resize(w, h);
    this.compositeMat.uniforms.uCloudTexelSize.value.set(2 / w, 2 / h);
  }

  render(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.PerspectiveCamera,
    absCam: THREE.Vector3,
    sunDir: THREE.Vector3,
    isReversedZ: boolean,
  ): void {
    const camR = absCam.length();
    const camAltM = camR - ATMO_PLANET_R_KM * 1000.0;
    const camAltKm = camAltM * 0.001;
    this._camUp.copy(absCam).divideScalar(Math.max(camR, 1));
    const sunZenithCos = this._camUp.dot(sunDir);

    // 1. Update Sky-View LUT when inside/near Earth's atmosphere
    if (this.atmoEnabled) {
      this.atmoLuts.updateSkyView(renderer, camAltM, sunZenithCos);
    }

    // 2. Render Opaque Scene + Stars/Sun into Linear HDR RenderTarget + DepthTexture
    renderer.setRenderTarget(this.sceneRT);
    const gl = renderer.getContext() as WebGL2RenderingContext;
    if (isReversedZ) {
      gl.clearDepth(0);
    }
    renderer.clear(true, true, false);
    renderer.render(scene, camera);

    // 3. Render Half-Res Depth-Aware Volumetric Clouds
    this.cloudPass.uniforms.uEnabled.value = this.cloudsEnabled ? 1.0 : 0.0;
    const cloudTex = this.cloudPass.render(
      renderer,
      camera,
      absCam,
      sunDir,
      this.sceneRT.depthTexture!,
      isReversedZ,
    );

    // 4. Composite Sky + Aerial Perspective + Clouds + Unified ACES Tonemap -> Screen
    camera.getWorldDirection(this._fwd);
    this._up.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
    this._right.crossVectors(this._fwd, this._up).normalize();
    this._up.crossVectors(this._right, this._fwd).normalize();

    const u = this.compositeMat.uniforms;
    u.uSceneColor.value = this.sceneRT.texture;
    u.uDepthTex.value = this.sceneRT.depthTexture;
    u.uCloudTex.value = cloudTex;
    u.uCamUp.value.copy(this._camUp);
    u.uCamAltKm.value = camAltKm;
    u.uCamFwd.value.copy(this._fwd);
    u.uCamRight.value.copy(this._right);
    u.uCamUpVec.value.copy(this._up);
    u.uTanHalfFov.value = Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5);
    u.uAspect.value = camera.aspect;
    u.uNear.value = camera.near;
    u.uFar.value = camera.far;
    u.uReversedZ.value = isReversedZ ? 1.0 : 0.0;
    u.uSunDir.value.copy(sunDir);
    u.uAtmoEnabled.value = this.atmoEnabled ? 1.0 : 0.0;
    u.uCloudsEnabled.value = this.cloudsEnabled ? 1.0 : 0.0;
    u.uToneMap.value = this.toneMapEnabled ? 1.0 : 0.0;
    u.uExposure.value = this.exposure;

    renderer.setRenderTarget(null);
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.render(this.compositeScene, this.compositeCam);
    renderer.autoClear = prevAutoClear;
  }

  dispose(): void {
    this.sceneRT.dispose();
    this.atmoLuts.dispose();
    this.cloudPass.dispose();
    this.compositeMat.dispose();
  }
}
