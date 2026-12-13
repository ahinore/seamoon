import * as THREE from 'three';
import { ATMO_PLANET_R_KM, atmosphereCommonGLSL, AtmosphereLUTs } from './atmosphereLut';
import { VolumetricCloudPass } from './clouds';

/**
 * Unified Linear HDR Offscreen Rendering, Multi-Pass Kawase Bloom & AgX Filmic Pipeline.
 *
 * Render flow per frame:
 *   1. Opaque + Sky Background (stars/sun) -> HalfFloat HDR RenderTarget + Float32 DepthTexture (Reversed-Z)
 *   2. Atmosphere Sky-View LUT update (192x108, skipped in deep space)
 *   3. Half-Res Depth-Aware Volumetric Clouds + Temporal Reprojection
 *   4. HDR Scene Composite (Sky + Aerial Perspective + Daytime Moon + Clouds) -> HDR Composite RT
 *   5. 5-Level Dual-Filter Kawase HDR Bloom (soft-knee threshold -> downsample -> upsample)
 *   6. Final Filmic Grade Pass: HDR + Bloom -> AgX Punchy Tonemapping + Subtle Vignette + sRGB Output
 */

const FULLSCREEN_VS = /* glsl */ `
  varying vec2 vUv;
  vec3 agxInline(vec3 val) {
    const mat3 agx_mat = mat3(
      0.842479062253094,  0.0423282422610123, 0.0423756549057051,
      0.0784335999999992, 0.878468636469772,  0.0784336,
      0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
       1.19687900512017,  -0.0528968517574562, -0.0529716355144438,
      -0.0980208811401368, 1.15190312990417,   -0.0980434501171241,
      -0.0990297440797205,-0.0989611768448433,  1.15107367264116
    );
    val = agx_mat * max(val, vec3(1e-6));
    val = clamp(log2(val), -12.47393, 4.026069);
    val = (val + 12.47393) / 16.5;
    vec3 x2 = val * val;
    vec3 x4 = x2 * x2;
    val = + 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4 - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
    float luma = dot(val, vec3(0.2126, 0.7152, 0.0722));
    val = luma + 1.18 * (pow(max(val, vec3(0.0)), vec3(1.16)) - luma);
    return clamp(agx_mat_inv * val, 0.0, 1.0);
  }

  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// Pass 4: Composite Scene + Physical Atmosphere + Clouds into Linear HDR buffer
const HDR_COMPOSITE_FS = /* glsl */ `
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
  uniform vec2 uCloudTexelSize;
  uniform float uUnderwaterDepthM;
  uniform float uTime;
  uniform float uMobile;
  uniform float uDirectTonemap;
  uniform float uExposure;
  uniform float uToneMap;

  ${atmosphereCommonGLSL}

  float readLinearDistKm(vec2 uv, vec3 rd, out bool isSky) {
    float d = texture2D(uDepthTex, uv).r;
    // Exact threshold: reversed-Z clears to 0.0; even the Moon at 400,000 km with near=0.5m has d ~ 1e-9.
    // Anything <= 1e-12 is cleared sky background.
    isSky = (uReversedZ > 0.5) ? (d <= 1e-12) : (d >= 1.0 - 1e-7);
    if (isSky) return 1e9;
    float viewZ = (uReversedZ > 0.5)
      ? (uNear * uFar) / max(uNear + d * (uFar - uNear), 1e-7)
      : (uNear * uFar) / max(uFar - d * (uFar - uNear), 1e-7);
    float cosRay = max(dot(rd, uCamFwd), 1e-4);
    return (viewZ / cosRay) * 0.001;
  }

  // Depth-aware bilateral upsampling of half-resolution clouds (prevents halos around mountains)
  vec4 sampleCloudsBilateral(vec2 uv, float centerDistKm, vec3 rd) {
    if (uMobile > 0.5) {
      return texture2D(uCloudTex, uv);
    }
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
      float w = exp(-relDiff * 16.0) + 1e-4;
      sum += texture2D(uCloudTex, suv) * w;
      wSum += w;
    }
    return sum / max(wSum, 1e-4);
  }

  vec3 agxInline(vec3 val) {
    const mat3 agx_mat = mat3(
      0.842479062253094,  0.0423282422610123, 0.0423756549057051,
      0.0784335999999992, 0.878468636469772,  0.0784336,
      0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
       1.19687900512017,  -0.0528968517574562, -0.0529716355144438,
      -0.0980208811401368, 1.15190312990417,   -0.0980434501171241,
      -0.0990297440797205,-0.0989611768448433,  1.15107367264116
    );
    val = agx_mat * max(val, vec3(1e-6));
    val = clamp(log2(val), -12.47393, 4.026069);
    val = (val + 12.47393) / 16.5;
    vec3 x2 = val * val;
    vec3 x4 = x2 * x2;
    val = + 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4 - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
    float luma = dot(val, vec3(0.2126, 0.7152, 0.0722));
    val = luma + 1.18 * (pow(max(val, vec3(0.0)), vec3(1.16)) - luma);
    return clamp(agx_mat_inv * val, 0.0, 1.0);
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

    if (uAtmoEnabled > 0.5 && uUnderwaterDepthM < 0.45) {
      // Treat both cleared sky AND celestial bodies beyond Earth's atmosphere (e.g. daytime Moon > 500 km)
      // through the exact same Sky-View LUT + Transmittance path when viewing from inside Earth's sky.
      bool beyondAtmo = isSky || (uCamAltKm < 90.0 && tSceneKm > 500.0);

      if (beyondAtmo) {
        vec2 tAtmo = atmoRaySphere(roKm, rd, ATMO_RA);
        if (tAtmo.y > 0.0) {
          if (uCamAltKm < 90.0) {
            vec3 skyLum = texture2D(uSkyViewLut, skyDirToUv(rd, uCamUp, uSunDir)).rgb;
            vec2 tPlanet = atmoRaySphere(roKm, rd, ATMO_RE);
            vec3 trans = (tPlanet.x > 0.0)
              ? vec3(0.0)
              : sampleTransmittance(uTransmittanceLut, ATMO_RE + max(uCamAltKm, 0.002), dot(rd, uCamUp));

            if (isSky) {
              // Suppress faint stars in bright daytime sky while preserving HDR sun disc
              float skyLuma = dot(skyLum, vec3(0.2126, 0.7152, 0.0722));
              float isSunDisc = smoothstep(2.0, 4.5, max(col.r, max(col.g, col.b)));
              float bgVis = mix(exp(-skyLuma * 22.0), 1.0, isSunDisc);
              // Subtle physical solar Mie corona around sun disc
              float sunCos = max(dot(rd, uSunDir), 0.0);
              vec3 sunCorona = trans * vec3(1.0, 0.90, 0.72)
                * (pow(sunCos, 96.0) * 0.55 + pow(sunCos, 16.0) * 0.055)
                * smoothstep(-0.08, 0.06, dot(uCamUp, uSunDir));
              col = col * trans * bgVis + skyLum + sunCorona;
            } else {
              // Distant celestial body (Moon) behind Earth's daytime sky:
              // Unlit lunar side (col ~ 0) seamlessly equals skyLum (never a black hole!),
              // sunlit crescent shines naturally through Earth's atmospheric transmittance.
              col = col * trans + skyLum;
            }
          } else {
            // Space / high-altitude view: LUT limb raymarch (14 steps on mobile, 32 on desktop)
            vec3 trans;
            int limbSteps = (uMobile > 0.5) ? 14 : 32;
            vec3 skyLum = integrateAtmosphere(
              uTransmittanceLut,
              uMultiScatterLut,
              roKm,
              rd,
              1e7,
              uSunDir,
              uSunIntensity,
              limbSteps,
              trans
            );
            col = col * trans + skyLum;
          }
        }
      } else {
        // Scene geometry (Earth terrain, sea, forests):
        // Physical Aerial Perspective over [tAtmoEnter, min(tAtmoExit, tSceneKm)]
        vec3 atmoT;
        int apSteps = (uCamAltKm > 80.0) ? ((uMobile > 0.5) ? 6 : 12) : ((uMobile > 0.5) ? 3 : 6);
        vec3 atmoIn = integrateAtmosphere(
          uTransmittanceLut,
          uMultiScatterLut,
          roKm,
          rd,
          tSceneKm,
          uSunDir,
          uSunIntensity,
          apSteps,
          atmoT
        );
        col = col * atmoT + atmoIn;
      }
    }

    // Premultiplied HDR volumetric cloud composite (depth-aware bilateral upsampling, skipped when submerged)
    if (uCloudsEnabled > 0.5 && uUnderwaterDepthM < 0.45) {
      vec4 cloud = sampleCloudsBilateral(vUv, tSceneKm, rd);
      float cloudTrans = clamp(1.0 - cloud.a, 0.0, 1.0);
      col = col * cloudTrans + cloud.rgb;
    }

    // ---- Physical Underwater Optics (Beer-Lambert absorption + depth fog + sunlit god-rays) ----
    if (uUnderwaterDepthM > 0.01) {
      float distM = isSky ? 600.0 : min(tSceneKm * 1000.0, 600.0);
      vec3 sigma = vec3(0.048, 0.014, 0.0072);
      vec3 waterTrans = exp(-distM * sigma);
      float sunDay = smoothstep(-0.12, 0.18, dot(uCamUp, uSunDir));
      vec3 depthAtten = exp(-uUnderwaterDepthM * vec3(0.026, 0.0090, 0.0045));
      float lookUp = smoothstep(-0.35, 0.85, dot(rd, uCamUp));
      vec3 shallowFog = mix(vec3(0.012, 0.145, 0.215), vec3(0.065, 0.39, 0.46), lookUp);
      vec3 deepFog    = mix(vec3(0.001, 0.006, 0.018), vec3(0.004, 0.025, 0.056), lookUp);
      vec3 fogCol = mix(deepFog, shallowFog, depthAtten) * (0.08 + 0.92 * sunDay);
      // Sunlit volumetric underwater light shafts looking upward toward the sun
      float sunShaft = pow(max(dot(rd, uSunDir), 0.0), 7.0) * smoothstep(-0.05, 0.65, dot(rd, uCamUp));
      float rayShimmer = 0.65 + 0.35 * sin(rd.x * 26.0 + uTime * 1.4) * cos(rd.z * 24.0 - uTime * 1.1);
      vec3 godRays = vec3(0.16, 0.58, 0.66) * sunShaft * rayShimmer * exp(-uUnderwaterDepthM / 45.0) * sunDay * (1.0 - waterTrans.b);
      float subBlend = smoothstep(0.0, 0.40, uUnderwaterDepthM);
      vec3 uwCol = col * waterTrans + fogCol * (1.0 - waterTrans) + godRays;
      col = mix(col, uwCol, subBlend);
    }

    col = max(col, vec3(0.0));
    // Single-pass direct-to-screen AgX tonemapping when bloom is disabled (eliminates hdrRT write+read on iPhone!)
    if (uDirectTonemap > 0.5) {
      float spaceT = smoothstep(40.0, 600.0, uCamAltKm);
      col *= mix(1.18, 1.02, spaceT) * uExposure;
      if (uToneMap > 0.5) {
        col = agxInline(col);
      } else {
        vec3 c = clamp(col, 0.0, 1.0);
        col = mix(c * 12.92, 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
      }
      vec2 centered = vUv * 2.0 - 1.0;
      col *= clamp(1.0 - dot(centered, centered) * 0.055, 0.86, 1.0);
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

// Pass 5a: Soft-knee HDR Bloom Prefilter + First Downsample (13-tap Jimenez filter)
const BLOOM_PREFILTER_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTex;
  uniform vec2 uTexelSize;
  uniform float uThreshold;
  uniform float uKnee;

  vec3 prefilter(vec3 c) {
    // Clamp extreme fireflies (e.g. direct sun core) so bloom stays silky smooth
    c = min(c, vec3(28.0));
    float br = max(c.r, max(c.g, c.b));
    float soft = br - uThreshold + uKnee;
    soft = clamp(soft, 0.0, 2.0 * uKnee);
    soft = soft * soft / max(4.0 * uKnee, 1e-5);
    float contrib = max(soft, br - uThreshold) / max(br, 1e-5);
    return c * contrib;
  }

  void main() {
    vec2 t = uTexelSize;
    vec3 a = prefilter(texture2D(uTex, vUv + vec2(-1.0, -1.0) * t).rgb);
    vec3 b = prefilter(texture2D(uTex, vUv + vec2( 1.0, -1.0) * t).rgb);
    vec3 c = prefilter(texture2D(uTex, vUv + vec2(-1.0,  1.0) * t).rgb);
    vec3 d = prefilter(texture2D(uTex, vUv + vec2( 1.0,  1.0) * t).rgb);
    vec3 e = prefilter(texture2D(uTex, vUv).rgb);
    vec3 outCol = e * 0.5 + (a + b + c + d) * 0.125;
    gl_FragColor = vec4(max(outCol, vec3(0.0)), 1.0);
  }
`;

// Pass 5b: Dual-Filter Kawase Downsample
const BLOOM_DOWN_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTex;
  uniform vec2 uTexelSize;

  void main() {
    vec2 t = uTexelSize;
    vec3 sum = texture2D(uTex, vUv).rgb * 4.0;
    sum += texture2D(uTex, vUv + vec2(-t.x, -t.y)).rgb;
    sum += texture2D(uTex, vUv + vec2( t.x, -t.y)).rgb;
    sum += texture2D(uTex, vUv + vec2(-t.x,  t.y)).rgb;
    sum += texture2D(uTex, vUv + vec2( t.x,  t.y)).rgb;
    gl_FragColor = vec4(sum * 0.125, 1.0);
  }
`;

// Pass 5c: Dual-Filter Kawase Upsample + Blend with finer mip
const BLOOM_UP_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uLowTex;
  uniform sampler2D uHighTex;
  uniform vec2 uTexelSize;
  uniform float uScatter;

  void main() {
    vec2 t = uTexelSize * 1.15;
    vec3 up = vec3(0.0);
    up += texture2D(uLowTex, vUv + vec2(-t.x * 2.0, 0.0)).rgb;
    up += texture2D(uLowTex, vUv + vec2( t.x * 2.0, 0.0)).rgb;
    up += texture2D(uLowTex, vUv + vec2(0.0, -t.y * 2.0)).rgb;
    up += texture2D(uLowTex, vUv + vec2(0.0,  t.y * 2.0)).rgb;
    up += texture2D(uLowTex, vUv + vec2(-t.x, -t.y)).rgb * 2.0;
    up += texture2D(uLowTex, vUv + vec2( t.x, -t.y)).rgb * 2.0;
    up += texture2D(uLowTex, vUv + vec2(-t.x,  t.y)).rgb * 2.0;
    up += texture2D(uLowTex, vUv + vec2( t.x,  t.y)).rgb * 2.0;
    up *= (1.0 / 12.0);

    vec3 hi = texture2D(uHighTex, vUv).rgb;
    gl_FragColor = vec4(hi + up * uScatter, 1.0);
  }
`;

// Pass 6: Final Filmic AgX Punchy Tonemapping + Bloom Combine + Subtle Vignette + sRGB
const FINAL_GRADE_FS = /* glsl */ `
  precision highp float;
  varying vec2 vUv;

  uniform sampler2D uHdrTex;
  uniform sampler2D uBloomTex;
  uniform float uExposure;
  uniform float uBloomStrength;
  uniform float uToneMap;
  uniform float uCamAltKm;

  // Troy Sobotka AgX Filmic Tonemapping (Benjamin Wrensch / Three.js r160+ exact fit)
  // Preserves natural sky sapphire blues and golden sunset hues without ACES yellow-clipping.
  vec3 agxDefaultContrastApprox(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
  }

  vec3 agx(vec3 val) {
    const mat3 agx_mat = mat3(
      0.842479062253094,  0.0423282422610123, 0.0423756549057051,
      0.0784335999999992, 0.878468636469772,  0.0784336,
      0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const float min_ev = -12.47393;
    const float max_ev = 4.026069;

    val = agx_mat * max(val, vec3(1e-6));
    val = clamp(log2(val), min_ev, max_ev);
    val = (val - min_ev) / (max_ev - min_ev);
    val = agxDefaultContrastApprox(val);
    return val;
  }

  vec3 agxLookPunchy(vec3 val) {
    const vec3 lw = vec3(0.2126, 0.7152, 0.0722);
    float luma = dot(val, lw);
    // Punchy cinematic look: deeper shadows, vibrant midtones, natural saturation
    vec3 slope = vec3(1.0);
    vec3 offset = vec3(0.0);
    vec3 power = vec3(1.16);
    float sat = 1.18;
    val = pow(max(val * slope + offset, vec3(0.0)), power);
    return luma + sat * (val - luma);
  }

  vec3 agxEotf(vec3 val) {
    const mat3 agx_mat_inv = mat3(
       1.19687900512017,  -0.0528968517574562, -0.0529716355144438,
      -0.0980208811401368, 1.15190312990417,   -0.0980434501171241,
      -0.0990297440797205,-0.0989611768448433,  1.15107367264116
    );
    val = agx_mat_inv * val;
    // Note: AgX curve already ends near sRGB-encoded perceptual space; convert back to linear
    // before exact sRGB or return directly. Here val is already display-encoded (gamma ~2.2).
    return clamp(val, 0.0, 1.0);
  }

  vec3 linearToSrgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
  }

  void main() {
    vec3 hdr = texture2D(uHdrTex, vUv).rgb;
    vec3 bloom = texture2D(uBloomTex, vUv).rgb;

    // Gentle altitude-adaptive exposure & bloom (crisp daylight/sunset glow inside atmo,
    // razor-sharp Blue Marble continents & cyclones in orbit)
    float spaceT = smoothstep(40.0, 600.0, uCamAltKm);
    float autoExp = mix(1.18, 1.02, spaceT) * uExposure;
    float effBloom = uBloomStrength * mix(1.0, 0.55, spaceT);

    vec3 col = (hdr + bloom * effBloom) * autoExp;

    if (uToneMap > 0.5) {
      col = agx(col);
      col = agxLookPunchy(col);
      col = agxEotf(col);
    } else {
      col = linearToSrgb(clamp(col, 0.0, 1.0));
    }

    // Subtle cinematic lens vignette (barely perceptible, frames horizon & orbit nicely)
    vec2 centered = vUv * 2.0 - 1.0;
    float vig = 1.0 - dot(centered, centered) * 0.055;
    col *= clamp(vig, 0.86, 1.0);

    gl_FragColor = vec4(col, 1.0);
  }
`;

const BLOOM_MIPS = 3;

export class RendererPipeline {
  readonly atmoLuts: AtmosphereLUTs;
  readonly cloudPass: VolumetricCloudPass;
  readonly sceneRT: THREE.WebGLRenderTarget;

  private readonly hdrRT: THREE.WebGLRenderTarget;
  private readonly bloomDownRTs: THREE.WebGLRenderTarget[] = [];
  private readonly bloomUpRTs: THREE.WebGLRenderTarget[] = [];

  private readonly quadScene: THREE.Scene;
  private readonly quadCam: THREE.OrthographicCamera;
  private readonly quadMesh: THREE.Mesh;

  private readonly hdrCompositeMat: THREE.ShaderMaterial;
  private readonly bloomPreMat: THREE.ShaderMaterial;
  private readonly bloomDownMat: THREE.ShaderMaterial;
  private readonly bloomUpMat: THREE.ShaderMaterial;
  private readonly finalGradeMat: THREE.ShaderMaterial;

  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _up = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3();

  atmoEnabled = true;
  cloudsEnabled = true;
  toneMapEnabled = true;
  bloomEnabled = true;
  exposure = 1.0;
  bloomStrength = 0.16;

  constructor(renderer: THREE.WebGLRenderer, width: number, height: number) {
    const w = Math.max(1, width);
    const h = Math.max(1, height);

    const depthTex = new THREE.DepthTexture(w, h);
    depthTex.format = THREE.DepthFormat;
    depthTex.type = THREE.FloatType;
    depthTex.minFilter = THREE.NearestFilter;
    depthTex.magFilter = THREE.NearestFilter;

    const hdrOpts: THREE.RenderTargetOptions = {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      depthBuffer: false,
      stencilBuffer: false,
    };

    this.sceneRT = new THREE.WebGLRenderTarget(w, h, {
      ...hdrOpts,
      depthBuffer: true,
      depthTexture: depthTex,
    });

    this.hdrRT = new THREE.WebGLRenderTarget(w, h, hdrOpts);

    // Build 5-level Kawase Bloom pyramid (half-res down to 1/32-res)
    let bw = Math.max(2, Math.floor(w * 0.5));
    let bh = Math.max(2, Math.floor(h * 0.5));
    for (let i = 0; i < BLOOM_MIPS; i++) {
      this.bloomDownRTs.push(new THREE.WebGLRenderTarget(bw, bh, hdrOpts));
      this.bloomUpRTs.push(new THREE.WebGLRenderTarget(bw, bh, hdrOpts));
      bw = Math.max(2, Math.floor(bw * 0.5));
      bh = Math.max(2, Math.floor(bh * 0.5));
    }

    this.atmoLuts = new AtmosphereLUTs(renderer);
    this.cloudPass = new VolumetricCloudPass(renderer, this.atmoLuts, w, h);

    this.quadScene = new THREE.Scene();
    this.quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    this.hdrCompositeMat = new THREE.ShaderMaterial({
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
        uCloudTexelSize: {
          value: new THREE.Vector2(
            1 / Math.max(this.cloudPass.resolution.x, 1),
            1 / Math.max(this.cloudPass.resolution.y, 1),
          ),
        },
        uUnderwaterDepthM: { value: 0.0 },
        uTime: { value: 0.0 },
        uMobile: { value: 0.0 },
        uDirectTonemap: { value: 0.0 },
        uExposure: { value: 1.0 },
        uToneMap: { value: 1.0 },
      },
      vertexShader: FULLSCREEN_VS,
      fragmentShader: HDR_COMPOSITE_FS,
      depthTest: false,
      depthWrite: false,
    });

    this.bloomPreMat = new THREE.ShaderMaterial({
      uniforms: {
        uTex: { value: this.hdrRT.texture },
        uTexelSize: { value: new THREE.Vector2(1 / w, 1 / h) },
        uThreshold: { value: 1.15 },
        uKnee: { value: 0.55 },
      },
      vertexShader: FULLSCREEN_VS,
      fragmentShader: BLOOM_PREFILTER_FS,
      depthTest: false,
      depthWrite: false,
    });

    this.bloomDownMat = new THREE.ShaderMaterial({
      uniforms: {
        uTex: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / w, 1 / h) },
      },
      vertexShader: FULLSCREEN_VS,
      fragmentShader: BLOOM_DOWN_FS,
      depthTest: false,
      depthWrite: false,
    });

    this.bloomUpMat = new THREE.ShaderMaterial({
      uniforms: {
        uLowTex: { value: null },
        uHighTex: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / w, 1 / h) },
        uScatter: { value: 0.72 },
      },
      vertexShader: FULLSCREEN_VS,
      fragmentShader: BLOOM_UP_FS,
      depthTest: false,
      depthWrite: false,
    });

    this.finalGradeMat = new THREE.ShaderMaterial({
      uniforms: {
        uHdrTex: { value: this.hdrRT.texture },
        uBloomTex: { value: this.bloomUpRTs[0].texture },
        uExposure: { value: 1.0 },
        uBloomStrength: { value: this.bloomStrength },
        uToneMap: { value: 1.0 },
        uCamAltKm: { value: 1.0 },
      },
      vertexShader: FULLSCREEN_VS,
      fragmentShader: FINAL_GRADE_FS,
      depthTest: false,
      depthWrite: false,
    });

    this.quadMesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.hdrCompositeMat);
    this.quadMesh.frustumCulled = false;
    this.quadScene.add(this.quadMesh);
  }

  setMobile(mobile: boolean): void {
    this.hdrCompositeMat.uniforms.uMobile.value = mobile ? 1.0 : 0.0;
    this.cloudPass.setMobile(mobile);
  }

  setCloudScale(scale: number): void {
    this.cloudPass.setScale(scale);
    const cr = this.cloudPass.resolution;
    this.hdrCompositeMat.uniforms.uCloudTexelSize.value.set(
      1 / Math.max(cr.x, 1),
      1 / Math.max(cr.y, 1),
    );
  }

  resize(width: number, height: number): void {
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    this.sceneRT.setSize(w, h);
    this.hdrRT.setSize(w, h);
    this.cloudPass.resize(w, h);
    const cr = this.cloudPass.resolution;
    this.hdrCompositeMat.uniforms.uCloudTexelSize.value.set(
      1 / Math.max(cr.x, 1),
      1 / Math.max(cr.y, 1),
    );

    let bw = Math.max(2, Math.floor(w * 0.5));
    let bh = Math.max(2, Math.floor(h * 0.5));
    for (let i = 0; i < BLOOM_MIPS; i++) {
      this.bloomDownRTs[i].setSize(bw, bh);
      this.bloomUpRTs[i].setSize(bw, bh);
      bw = Math.max(2, Math.floor(bw * 0.5));
      bh = Math.max(2, Math.floor(bh * 0.5));
    }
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

    const underwaterDepthM = camAltM < 0 ? Math.max(-camAltM, 0) : 0;

    // 1. Update Sky-View LUT when inside/near Earth's atmosphere
    if (this.atmoEnabled) {
      this.atmoLuts.updateSkyView(renderer, Math.max(camAltM, 1), sunZenithCos);
    }

    // 2. Render Opaque Scene + Stars/Sun into Linear HDR RenderTarget + DepthTexture
    renderer.setRenderTarget(this.sceneRT);
    const gl = renderer.getContext() as WebGL2RenderingContext;
    if (isReversedZ) {
      gl.clearDepth(0);
    }
    renderer.clear(true, true, false);
    renderer.render(scene, camera);

    // 3. Render Half-Res Depth-Aware Volumetric Clouds (skip when submerged)
    this.cloudPass.uniforms.uEnabled.value = (this.cloudsEnabled && underwaterDepthM < 0.45) ? 1.0 : 0.0;
    const cloudTex = this.cloudPass.render(
      renderer,
      camera,
      absCam,
      sunDir,
      this.sceneRT.depthTexture!,
      isReversedZ,
    );

    // 4. Composite Sky + Aerial Perspective + Daytime Moon + Clouds -> HDR RT
    camera.getWorldDirection(this._fwd);
    this._up.set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
    this._right.crossVectors(this._fwd, this._up).normalize();
    this._up.crossVectors(this._right, this._fwd).normalize();

    const u = this.hdrCompositeMat.uniforms;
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
    // Hand off seamlessly from 3D volumetric clouds (<= 320 km) to the 1-pass Analytic Orbital Cloud Shell (> 140 km)
    u.uCloudsEnabled.value = (this.cloudsEnabled && camAltKm <= 320.0 && underwaterDepthM < 0.45) ? 1.0 : 0.0;
    u.uUnderwaterDepthM.value = underwaterDepthM;
    u.uTime.value = performance.now() * 0.001;

    const doBloom = this.bloomEnabled && this.bloomStrength > 0.001;
    u.uDirectTonemap.value = doBloom ? 0.0 : 1.0;
    u.uExposure.value = this.exposure;
    u.uToneMap.value = this.toneMapEnabled ? 1.0 : 0.0;

    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;

    if (!doBloom) {
      // Fast single-pass path (mobile / Fast preset): composite + AgX directly to screen (zero hdrRT bandwidth!)
      this.quadMesh.material = this.hdrCompositeMat;
      renderer.setRenderTarget(null);
      renderer.render(this.quadScene, this.quadCam);
      renderer.autoClear = prevAutoClear;
      return;
    }

    this.quadMesh.material = this.hdrCompositeMat;
    renderer.setRenderTarget(this.hdrRT);
    renderer.render(this.quadScene, this.quadCam);

    // 5. 3-Level Dual-Filter Kawase HDR Bloom
    if (doBloom) {
      // Prefilter hdrRT -> bloomDownRTs[0]
      this.bloomPreMat.uniforms.uTex.value = this.hdrRT.texture;
      this.bloomPreMat.uniforms.uTexelSize.value.set(1 / this.hdrRT.width, 1 / this.hdrRT.height);
      this.quadMesh.material = this.bloomPreMat;
      renderer.setRenderTarget(this.bloomDownRTs[0]);
      renderer.render(this.quadScene, this.quadCam);

      // Downsample chain
      this.quadMesh.material = this.bloomDownMat;
      for (let i = 1; i < BLOOM_MIPS; i++) {
        const src = this.bloomDownRTs[i - 1];
        const dst = this.bloomDownRTs[i];
        this.bloomDownMat.uniforms.uTex.value = src.texture;
        this.bloomDownMat.uniforms.uTexelSize.value.set(1 / src.width, 1 / src.height);
        renderer.setRenderTarget(dst);
        renderer.render(this.quadScene, this.quadCam);
      }

      // Upsample + accumulate chain (bottom -> top)
      this.quadMesh.material = this.bloomUpMat;
      let prevUp = this.bloomDownRTs[BLOOM_MIPS - 1];
      for (let i = BLOOM_MIPS - 2; i >= 0; i--) {
        const hi = this.bloomDownRTs[i];
        const dst = this.bloomUpRTs[i];
        this.bloomUpMat.uniforms.uLowTex.value = prevUp.texture;
        this.bloomUpMat.uniforms.uHighTex.value = hi.texture;
        this.bloomUpMat.uniforms.uTexelSize.value.set(1 / prevUp.width, 1 / prevUp.height);
        renderer.setRenderTarget(dst);
        renderer.render(this.quadScene, this.quadCam);
        prevUp = dst;
      }
    }

    // 6. Final AgX Punchy Tonemap + Bloom + Vignette -> Screen
    const fu = this.finalGradeMat.uniforms;
    fu.uHdrTex.value = this.hdrRT.texture;
    fu.uBloomTex.value = this.bloomUpRTs[0].texture;
    fu.uExposure.value = this.exposure;
    fu.uBloomStrength.value = this.bloomEnabled ? this.bloomStrength : 0.0;
    fu.uToneMap.value = this.toneMapEnabled ? 1.0 : 0.0;
    fu.uCamAltKm.value = camAltKm;

    this.quadMesh.material = this.finalGradeMat;
    renderer.setRenderTarget(null);
    renderer.render(this.quadScene, this.quadCam);

    renderer.autoClear = prevAutoClear;
  }

  dispose(): void {
    this.sceneRT.dispose();
    this.hdrRT.dispose();
    for (const rt of this.bloomDownRTs) rt.dispose();
    for (const rt of this.bloomUpRTs) rt.dispose();
    this.atmoLuts.dispose();
    this.cloudPass.dispose();
    this.hdrCompositeMat.dispose();
    this.bloomPreMat.dispose();
    this.bloomDownMat.dispose();
    this.bloomUpMat.dispose();
    this.finalGradeMat.dispose();
    this.quadMesh.geometry.dispose();
  }
}
