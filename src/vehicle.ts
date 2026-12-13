import * as THREE from 'three';
import { EARTH, MOON } from './frames';
import { terrainHeight } from './terrain';
import { moonHeight } from './moon';
import type { CameraRig } from './cameraRig';
import type { WorldOrigin } from './world';

const clamp = (x: number, a: number, b: number): number => (x < a ? a : x > b ? b : x);

function makeVehicleMat(
  uSunDir: { value: THREE.Vector3 },
  baseColor: [number, number, number],
  roughness: number,
  metallic: number,
  emissive: [number, number, number] = [0, 0, 0],
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSunDir,
      uColor: { value: new THREE.Vector3(...baseColor) },
      uRough: { value: roughness },
      uMetal: { value: metallic },
      uEmissive: { value: new THREE.Vector3(...emissive) },
      uEmissiveScale: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vN;
      varying vec3 vW;
      void main() {
        vN = normalize(mat3(modelMatrix) * normal);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vW = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      uniform vec3 uSunDir;
      uniform vec3 uColor;
      uniform float uRough;
      uniform float uMetal;
      uniform vec3 uEmissive;
      uniform float uEmissiveScale;
      varying vec3 vN;
      varying vec3 vW;
      void main() {
        vec3 N = normalize(vN);
        vec3 V = normalize(cameraPosition - vW);
        vec3 L = normalize(uSunDir);
        float ndl = max(dot(N, L), 0.0);
        vec3 H = normalize(V + L);
        float ndh = max(dot(N, H), 0.0);
        float ndv = max(dot(N, V), 0.001);

        // Simple calibrated linear HDR direct + hemisphere sky ambient + GGX highlight
        float dayAmt = smoothstep(-0.18, 0.18, L.y * 0.35 + ndl * 0.65);
        vec3 sunCol = vec3(2.35, 2.20, 1.98);
        vec3 skyAmb = mix(vec3(0.03, 0.04, 0.06), vec3(0.28, 0.36, 0.52), dayAmt);

        vec3 diff = uColor * (1.0 - uMetal * 0.75) * (sunCol * ndl + skyAmb * (0.45 + 0.55 * max(N.y, 0.0)));

        float a = max(uRough * uRough, 0.02);
        float a2 = a * a;
        float denom = ndh * ndh * (a2 - 1.0) + 1.0;
        float D = a2 / (3.14159 * denom * denom + 1e-5);
        vec3 F0 = mix(vec3(0.04), uColor, uMetal);
        vec3 F = F0 + (vec3(1.0) - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
        vec3 spec = min(D * F / (4.0 * ndv * max(ndl, 0.05) + 0.25), vec3(6.0)) * sunCol * ndl;
        // Subtle metallic sky reflection
        vec3 envRef = skyAmb * F * (1.0 - uRough * 0.75) * 1.4;

        vec3 col = diff + spec + envRef + uEmissive * uEmissiveScale;
        gl_FragColor = vec4(max(col, vec3(0.0)), 1.0);
      }
    `,
  });
}

/**
 * Ground Vehicle / Off-Road Buggy & Lunar Rover Controller (B key).
 *
 * Works seamlessly on BOTH Earth (g = 9.81 m/s², amphibious buoyancy on water)
 * and the Moon (g = 1.62 m/s² low-G crater jumps), with 4-wheel terrain normal
 * alignment, visible spinning/steering wheels, glowing headlights & brake lights,
 * and Chase (3rd-person) / Cockpit (1st-person) camera toggle (X key).
 */
export class GroundVehicle {
  active = false;
  body: 'earth' | 'moon' = 'earth';
  firstPerson = false;

  /** Absolute double-precision position of the vehicle center (wheel contact base). */
  readonly absPos = new THREE.Vector3();
  /** Vehicle forward speed along heading, m/s (signed: negative = reverse). */
  speed = 0;
  /** Vertical velocity along local radial zenith, m/s (for jumps & crests). */
  vUp = 0;
  onGround = true;
  inWater = false;

  /** Root 3D group added to the main scene (frame-relative positioned each frame). */
  readonly mesh = new THREE.Group();

  private headingFwd = new THREE.Vector3(0, 0, -1); // unit tangent direction on sphere
  private smoothUp = new THREE.Vector3(0, 1, 0);
  private steerAngle = 0;
  private wheelSpin = 0;
  private orbitYaw = 0;
  private orbitPitch = 0.22; // slight look-down angle in chase camera
  private braking = false;

  private readonly frontPivots: THREE.Group[] = [];
  private readonly wheelMeshes: THREE.Mesh[] = [];
  private readonly brakeMat: THREE.ShaderMaterial;
  private readonly headMat: THREE.ShaderMaterial;

  // Scratch vectors (zero per-frame allocations)
  private readonly _up = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _surfN = new THREE.Vector3();
  private readonly _pFL = new THREE.Vector3();
  private readonly _pFR = new THREE.Vector3();
  private readonly _pRL = new THREE.Vector3();
  private readonly _pRR = new THREE.Vector3();
  private readonly _e1 = new THREE.Vector3();
  private readonly _e2 = new THREE.Vector3();
  private readonly _m = new THREE.Matrix4();
  private readonly _q = new THREE.Quaternion();
  private readonly _camPos = new THREE.Vector3();
  private readonly _camTgt = new THREE.Vector3();
  private readonly _camQ = new THREE.Quaternion();
  private readonly _camFwd = new THREE.Vector3();
  private readonly _camRight = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3();

  constructor(scene: THREE.Scene, uSunDir: { value: THREE.Vector3 }) {
    const bodyMat   = makeVehicleMat(uSunDir, [0.76, 0.26, 0.10], 0.34, 0.35); // expedition Mars-orange metallic
    const trimMat   = makeVehicleMat(uSunDir, [0.14, 0.16, 0.19], 0.55, 0.45); // dark titanium armor
    const glassMat  = makeVehicleMat(uSunDir, [0.06, 0.14, 0.22], 0.08, 0.65); // tinted canopy glass
    const tireMat   = makeVehicleMat(uSunDir, [0.07, 0.075, 0.08], 0.85, 0.05); // rugged rubber tires
    const rimMat    = makeVehicleMat(uSunDir, [0.68, 0.72, 0.78], 0.28, 0.85); // brushed alloy rims
    this.headMat    = makeVehicleMat(uSunDir, [1.0, 0.95, 0.85], 0.15, 0.0, [4.5, 4.0, 3.0]);
    this.brakeMat   = makeVehicleMat(uSunDir, [0.7, 0.05, 0.04], 0.25, 0.0, [2.8, 0.12, 0.08]);

    // Vehicle local frame: +X right, +Y up, -Z forward (matches Three.js camera convention!)
    // Lower armored chassis tub
    const tub = new THREE.Mesh(new THREE.BoxGeometry(1.95, 0.46, 4.25), trimMat);
    tub.position.set(0, 0.66, 0);
    this.mesh.add(tub);

    // Main sculpted body shell
    const bodyShell = new THREE.Mesh(new THREE.BoxGeometry(1.86, 0.40, 3.70), bodyMat);
    bodyShell.position.set(0, 0.96, 0.08);
    this.mesh.add(bodyShell);

    // Sloped front hood
    const hood = new THREE.Mesh(new THREE.BoxGeometry(1.66, 0.22, 1.35), bodyMat);
    hood.position.set(0, 1.12, -1.15);
    hood.rotation.x = 0.14;
    this.mesh.add(hood);

    // Tinted glass cockpit cabin
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.52, 0.56, 1.75), glassMat);
    cabin.position.set(0, 1.36, 0.18);
    this.mesh.add(cabin);

    // Roof rack / roll-cage cap
    const roof = new THREE.Mesh(new THREE.BoxGeometry(1.44, 0.10, 1.48), trimMat);
    roof.position.set(0, 1.66, 0.24);
    this.mesh.add(roof);

    // Rear spoiler / equipment rack
    const wing = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.08, 0.34), trimMat);
    wing.position.set(0, 1.56, 1.78);
    this.mesh.add(wing);
    for (const sx of [-0.68, 0.68]) {
      const strut = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.46, 0.22), trimMat);
      strut.position.set(sx, 1.32, 1.72);
      this.mesh.add(strut);
    }

    // Front bumper & glowing LED headlights (-Z is front)
    const bumperF = new THREE.Mesh(new THREE.BoxGeometry(2.04, 0.24, 0.24), trimMat);
    bumperF.position.set(0, 0.62, -2.14);
    this.mesh.add(bumperF);
    for (const sx of [-0.66, 0.66]) {
      const hl = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.14, 0.08), this.headMat);
      hl.position.set(sx, 0.96, -2.06);
      this.mesh.add(hl);
    }

    // Rear LED tail/brake light bar (+Z is rear)
    for (const sx of [-0.68, 0.68]) {
      const tl = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.14, 0.08), this.brakeMat);
      tl.position.set(sx, 1.00, 2.08);
      this.mesh.add(tl);
    }

    // 4 chunky off-road wheels (radius 0.50 m, width 0.42 m)
    const wheelGeo = new THREE.CylinderGeometry(0.50, 0.50, 0.42, 16);
    wheelGeo.rotateZ(Math.PI * 0.5); // align cylinder axle along +X
    const rimGeo = new THREE.CylinderGeometry(0.28, 0.28, 0.45, 10);
    rimGeo.rotateZ(Math.PI * 0.5);
    const hubBarGeo = new THREE.BoxGeometry(0.47, 0.10, 0.44);

    const wheelCoords: [number, number, boolean][] = [
      [-1.08, -1.42, true],  // front-left
      [ 1.08, -1.42, true],  // front-right
      [-1.08,  1.38, false], // rear-left
      [ 1.08,  1.38, false], // rear-right
    ];
    for (const [wx, wz, isFront] of wheelCoords) {
      const pivot = new THREE.Group();
      pivot.position.set(wx, 0.50, wz);
      const tire = new THREE.Mesh(wheelGeo, tireMat);
      const rim = new THREE.Mesh(rimGeo, rimMat);
      const bar = new THREE.Mesh(hubBarGeo, bodyMat);
      tire.add(rim, bar);
      pivot.add(tire);
      this.mesh.add(pivot);
      this.wheelMeshes.push(tire);
      if (isFront) this.frontPivots.push(pivot);
    }

    this.mesh.visible = false;
    this.mesh.frustumCulled = false;
    scene.add(this.mesh);
  }

  /** Sample terrain surface radius (m from body center) at unit direction `u`. */
  private sampleSurfaceR(body: 'earth' | 'moon', u: THREE.Vector3): { surfR: number; rawH: number } {
    if (body === 'moon') {
      const h = moonHeight(u.x, u.y, u.z, 0);
      return { surfR: MOON.radius + h, rawH: h };
    }
    const h = terrainHeight(u.x, u.y, u.z, 0);
    // Amphibious water surface at sea level (h = 0) when driving into the sea
    return { surfR: EARTH.radius + Math.max(h, 0), rawH: h };
  }

  /** Enter ground vehicle mode directly beneath the current camera position! */
  enter(absCam: THREE.Vector3, camera: THREE.PerspectiveCamera, body: 'earth' | 'moon'): void {
    this.active = true;
    this.body = body;
    const center = body === 'moon' ? MOON.center : EARTH.center;
    this._up.copy(absCam).sub(center).normalize();
    const { surfR, rawH } = this.sampleSurfaceR(body, this._up);
    this.inWater = body === 'earth' && rawH < 0;

    // Place vehicle cleanly on the ground directly beneath the camera
    this.absPos.copy(center).addScaledVector(this._up, surfR + 0.05);
    this.smoothUp.copy(this._up);

    // Align vehicle heading with camera's current horizontal facing direction
    camera.getWorldDirection(this._fwd);
    this._fwd.addScaledVector(this._up, -this._fwd.dot(this._up));
    if (this._fwd.lengthSq() < 1e-4) {
      const ref = Math.abs(this._up.y) < 0.9 ? this._e1.set(0, 1, 0) : this._e1.set(1, 0, 0);
      this._fwd.crossVectors(ref, this._up);
    }
    this.headingFwd.copy(this._fwd).normalize();

    this.speed = 0;
    this.vUp = 0;
    this.onGround = true;
    this.steerAngle = 0;
    this.orbitYaw = 0;
    this.orbitPitch = 0.22;
    this.mesh.visible = !this.firstPerson;
  }

  exit(): void {
    this.active = false;
    this.mesh.visible = false;
  }

  toggleView(): boolean {
    this.firstPerson = !this.firstPerson;
    if (this.active) this.mesh.visible = !this.firstPerson;
    return this.firstPerson;
  }

  /** Keep vehicle co-moving with the Moon when driving on the lunar surface. */
  applyBodyDelta(dBody: THREE.Vector3): void {
    if (this.active && this.body === 'moon') {
      this.absPos.add(dBody);
    }
  }

  /** Step vehicle physics, 4-wheel terrain suspension, visuals, and chase/cockpit camera. */
  step(dt: number, rig: CameraRig, world: WorldOrigin): void {
    if (!this.active) return;
    const center = this.body === 'moon' ? MOON.center : EARTH.center;
    const g = this.body === 'moon' ? 1.62 : 9.81;

    // Local radial zenith & orthonormal horizontal basis
    this._up.copy(this.absPos).sub(center).normalize();
    // Re-orthogonalize headingFwd onto current tangent plane (tracks planet curvature seamlessly!)
    this.headingFwd.addScaledVector(this._up, -this.headingFwd.dot(this._up));
    if (this.headingFwd.lengthSq() < 1e-6) {
      const ref = Math.abs(this._up.y) < 0.9 ? this._e1.set(0, 1, 0) : this._e1.set(1, 0, 0);
      this.headingFwd.crossVectors(ref, this._up);
    }
    this.headingFwd.normalize();
    this._right.crossVectors(this.headingFwd, this._up).normalize();

    // ---- Driving Inputs (keyboard + analog virtual thumbstick) ----
    const stickGas = Math.max(rig.virtualStickY, 0);
    const stickRev = Math.max(-rig.virtualStickY, 0);
    const accelIn = Math.max((rig.isDown('KeyW') || rig.isDown('ArrowUp')) ? 1 : 0, stickGas);
    const brakeIn = Math.max((rig.isDown('KeyS') || rig.isDown('ArrowDown')) ? 1 : 0, stickRev);
    const keySteer = ((rig.isDown('KeyA') || rig.isDown('ArrowLeft')) ? 1 : 0)
                   - ((rig.isDown('KeyD') || rig.isDown('ArrowRight')) ? 1 : 0);
    const steerIn = clamp(keySteer - rig.virtualStickX, -1, 1);
    const turbo   = rig.isDown('ShiftLeft') || rig.isDown('ShiftRight');
    const jumpIn  = rig.isDown('Space');

    const mult = clamp(rig.speedMultiplier, 1, 5);
    const maxSpeed = (turbo ? 82 : 48) * (0.75 + 0.25 * mult) * (this.inWater ? 0.55 : 1.0);
    const maxRev   = -18;
    const engineAccel = (turbo ? 38 : 22) * (this.inWater ? 0.6 : 1.0);

    this.braking = false;
    if (accelIn > 0) {
      if (this.speed < 0) {
        this.speed = Math.min(0, this.speed + 42 * dt);
        this.braking = true;
      } else {
        const taper = clamp(1 - this.speed / maxSpeed, 0.08, 1);
        this.speed += engineAccel * taper * dt;
      }
    } else if (brakeIn > 0) {
      if (this.speed > 0.5) {
        this.speed = Math.max(0, this.speed - 45 * dt);
        this.braking = true;
      } else {
        this.speed = Math.max(maxRev, this.speed - 14 * dt);
      }
    } else {
      // Natural rolling resistance + aerodynamic drag
      const drag = (this.inWater ? 1.8 : 0.45) + 0.008 * Math.abs(this.speed);
      this.speed *= Math.exp(-drag * dt);
      if (Math.abs(this.speed) < 0.05) this.speed = 0;
    }

    // Smooth steering (front wheels turn visibly, tighter at low speed, stable at high speed)
    const targetSteer = steerIn * 0.55;
    this.steerAngle += (targetSteer - this.steerAngle) * (1 - Math.exp(-dt * 12));
    const speedFactor = clamp(Math.abs(this.speed) / 4.5, 0, 1) * (1 / (1 + Math.abs(this.speed) * 0.018));
    const steerSign = this.speed >= -0.1 ? 1 : -1;
    const yawDelta = this.steerAngle * 2.55 * speedFactor * steerSign * dt;
    if (Math.abs(yawDelta) > 1e-6) {
      this._q.setFromAxisAngle(this._up, yawDelta);
      this.headingFwd.applyQuaternion(this._q).normalize();
      this._right.crossVectors(this.headingFwd, this._up).normalize();
    }

    // Jump / Thruster hop (great fun over Moon craters & desert dunes!)
    if (jumpIn && this.onGround) {
      this.vUp = this.body === 'moon' ? 6.2 : 9.2;
      this.onGround = false;
    }

    // Integrate horizontal motion + radial gravity
    this.absPos.addScaledVector(this.headingFwd, this.speed * dt);
    this.vUp -= g * dt;
    this.absPos.addScaledVector(this._up, this.vUp * dt);

    // ---- 4-Wheel Real Terrain Contact & Surface Normal Alignment ----
    this._up.copy(this.absPos).sub(center).normalize();
    const curR = this.absPos.distanceTo(center);
    const { surfR, rawH } = this.sampleSurfaceR(this.body, this._up);
    this.inWater = this.body === 'earth' && rawH < 0;

    if (curR <= surfR + 0.02) {
      this.absPos.copy(center).addScaledVector(this._up, surfR + 0.02);
      if (this.vUp < 0) this.vUp = 0;
      this.onGround = true;
    } else if (curR > surfR + 0.35) {
      this.onGround = false;
    }

    // Sample 4 wheel ground heights to compute exact terrain tilt (pitch & roll)
    const halfW = 1.08;
    const halfL = 1.40;
    const samplePt = (out: THREE.Vector3, dx: number, dz: number): void => {
      out.copy(this._up).multiplyScalar(surfR)
        .addScaledVector(this._right, dx)
        .addScaledVector(this.headingFwd, -dz)
        .normalize();
      const { surfR: rPt } = this.sampleSurfaceR(this.body, out);
      out.multiplyScalar(rPt);
    };
    samplePt(this._pFL, -halfW, -halfL);
    samplePt(this._pFR,  halfW, -halfL);
    samplePt(this._pRL, -halfW,  halfL);
    samplePt(this._pRR,  halfW,  halfL);

    // Cross diagonals for smooth averaged 4-wheel surface normal
    this._e1.copy(this._pFR).sub(this._pRL);
    this._e2.copy(this._pFL).sub(this._pRR);
    this._surfN.crossVectors(this._e1, this._e2);
    if (this._surfN.dot(this._up) < 0) this._surfN.negate();
    if (this._surfN.lengthSq() > 1e-6) {
      this._surfN.normalize();
      // Gently limit extreme cliff tilt so suspension feels stable
      if (this._surfN.dot(this._up) < 0.65) {
        this._surfN.lerp(this._up, 0.5).normalize();
      }
    } else {
      this._surfN.copy(this._up);
    }

    const targetUp = this.onGround ? this._surfN : this._up;
    this.smoothUp.lerp(targetUp, 1 - Math.exp(-dt * (this.onGround ? 12 : 2.5))).normalize();

    // Build orthonormal chassis basis (+X right, +Y smoothUp, +Z back = -fwd)
    this._right.crossVectors(this.headingFwd, this.smoothUp).normalize();
    this._fwd.crossVectors(this.smoothUp, this._right).normalize();
    this._m.makeBasis(this._right, this.smoothUp, this._e1.copy(this._fwd).negate());

    // Update 3D mesh in floating-origin frame-relative coordinates!
    this.mesh.position.copy(this.absPos).sub(world.origin);
    this.mesh.quaternion.setFromRotationMatrix(this._m);

    // Spin wheels & steer front wheels visibly
    this.wheelSpin += (this.speed / 0.50) * dt;
    for (const w of this.wheelMeshes) w.rotation.x = -this.wheelSpin;
    for (const p of this.frontPivots) p.rotation.y = this.steerAngle;

    // Brighten brake lights when braking
    this.brakeMat.uniforms.uEmissiveScale.value = this.braking ? 3.2 : 0.7;
    this.headMat.uniforms.uEmissiveScale.value = 1.6;

    // ---- Camera Update (3rd-Person Chase OR 1st-Person Driver Cockpit) ----
    const { dx, dy } = rig.consumeLookDelta();
    const lookGain = 0.0022 * rig.mouseSensitivity;
    if (Math.abs(dx) > 0.1 || Math.abs(dy) > 0.1) {
      this.orbitYaw -= dx * lookGain;
      this.orbitPitch = clamp(this.orbitPitch + dy * lookGain, -0.25, 0.95);
    } else if (Math.abs(this.speed) > 2.0) {
      // Gently re-center behind the buggy while driving forward
      this.orbitYaw *= Math.exp(-dt * 2.2);
      this.orbitPitch += (0.22 - this.orbitPitch) * (1 - Math.exp(-dt * 1.4));
    }

    if (this.firstPerson) {
      // Driver eye position above front hood looking forward along heading
      this._camPos.copy(this.mesh.position)
        .addScaledVector(this.smoothUp, 1.72)
        .addScaledVector(this._fwd, 0.35);
      this._camFwd.copy(this._fwd);
      if (Math.abs(this.orbitYaw) > 1e-4) {
        this._q.setFromAxisAngle(this.smoothUp, this.orbitYaw);
        this._camFwd.applyQuaternion(this._q).normalize();
      }
      this._camRight.crossVectors(this._camFwd, this.smoothUp).normalize();
      if (Math.abs(this.orbitPitch - 0.12) > 1e-4) {
        this._q.setFromAxisAngle(this._camRight, -(this.orbitPitch - 0.12) * 0.65);
        this._camFwd.applyQuaternion(this._q).normalize();
      }
      this._camUp.crossVectors(this._camRight, this._camFwd).normalize();
      this._m.makeBasis(this._camRight, this._camUp, this._e1.copy(this._camFwd).negate());
      this._camQ.setFromRotationMatrix(this._m);
      rig.camera.position.copy(this._camPos);
      rig.camera.quaternion.copy(this._camQ);
    } else {
      // Smooth 3rd-person chase camera behind & above the buggy/rover
      const dist = 8.8;
      this._camFwd.copy(this._fwd);
      if (Math.abs(this.orbitYaw) > 1e-4) {
        this._q.setFromAxisAngle(this._up, this.orbitYaw);
        this._camFwd.applyQuaternion(this._q).normalize();
      }
      const horizD = dist * Math.cos(this.orbitPitch);
      const vertD  = dist * Math.sin(this.orbitPitch) + 2.3;
      this._camPos.copy(this.mesh.position)
        .addScaledVector(this._camFwd, -horizD)
        .addScaledVector(this._up, vertD);

      // Keep chase camera strictly above terrain so hills behind the buggy never clip the camera!
      this._e2.copy(this._camPos).add(world.origin).sub(center);
      const camR = this._e2.length();
      this._e2.divideScalar(Math.max(camR, 1));
      const { surfR: camSurfR } = this.sampleSurfaceR(this.body, this._e2);
      if (camR < camSurfR + 1.2) {
        this._camPos.copy(center).addScaledVector(this._e2, camSurfR + 1.2).sub(world.origin);
      }

      // Look smoothly at a point slightly ahead & above the buggy roof
      this._camTgt.copy(this.mesh.position)
        .addScaledVector(this.smoothUp, 1.55)
        .addScaledVector(this._fwd, 2.2);
      this._camFwd.copy(this._camTgt).sub(this._camPos).normalize();
      this._camRight.crossVectors(this._camFwd, this._up).normalize();
      this._camUp.crossVectors(this._camRight, this._camFwd).normalize();
      this._m.makeBasis(this._camRight, this._camUp, this._e1.copy(this._camFwd).negate());
      this._camQ.setFromRotationMatrix(this._m);
      rig.camera.position.copy(this._camPos);
      rig.camera.quaternion.copy(this._camQ);
    }

    rig.currentSpeed = Math.abs(this.speed);
  }

  /** World-frame position slightly ahead of the vehicle headlights (for night lamp pool). */
  getHeadlightRelPos(out: THREE.Vector3): THREE.Vector3 {
    return out.copy(this.mesh.position)
      .addScaledVector(this.smoothUp, 1.4)
      .addScaledVector(this._fwd, 6.0);
  }

  statusLine(): string {
    const kmh = Math.round(Math.abs(this.speed) * 3.6);
    const kind = this.body === 'moon' ? 'LUNAR ROVER' : (this.inWater ? 'AMPHIBIOUS BUGGY' : 'GROUND BUGGY');
    const view = this.firstPerson ? '1st-person(X)' : 'Chase(X)';
    const air = this.onGround ? '' : '  AIRBORNE';
    return `${kind}  ${kmh} km/h (${Math.abs(this.speed).toFixed(1)} m/s)  ${view}${air}`;
  }
}
