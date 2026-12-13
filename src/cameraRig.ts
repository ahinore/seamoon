import * as THREE from 'three';

const clamp = (x: number, a: number, b: number) => Math.min(Math.max(x, a), b);

/**
 * Free-flight camera rig with quaternion attitude.
 *
 * Orientation is a single quaternion (no Euler yaw/pitch): turning is applied
 * in the camera's LOCAL frame — yaw around your own head-up axis, pitch around
 * your own right axis — so looking around works identically at the nadir, at
 * the poles, and in deep space (no gimbal degeneration, pitch is unclamped).
 *
 * Side effect of local-frame turning: combined yaw+pitch accumulates an
 * apparent roll relative to the horizon. When autoLevel is on (R toggles),
 * each frame slerps the roll component out against the local zenith
 * (radial direction), preserving the forward direction exactly — the horizon
 * stays level while looking direction stays fully free.
 */
export class CameraRig {
  readonly camera: THREE.PerspectiveCamera;
  mouseLocked = false;
  currentSpeed = 0;
  /**
   * M11n3: altitude of the NEAR CLOUD HULL above the surface (earth only,
   * Infinity elsewhere). The rig's altitude is SEA-LEVEL (terrain included),
   * so hovering over high terrain put the hull surface (2.6 km - sea-level
   * altitude) BEHIND the near plane — the whole near-hull cloud layer
   * clipped away and "no clouds rendered above the horizon when inside or
   * below the deck". near is capped at 40% of the hull clearance.
   */
  nearCapAlt = Infinity;
  speedMultiplier = 1;
  /** User-tunable mouse sensitivity multiplier (0.2 .. 3.0, persisted in localStorage). */
  mouseSensitivity = 1.0;
  autoLevel = true;
  /** Flight-mode stick deflections (-1..1, spring-centered). FlightModel reads. */
  readonly ctl = { pitch: 0, roll: 0, yaw: 0 };
  /** When true, update() drives the flight stick instead of the free camera. */
  stickMode = false;
  /** When true, aircraft-style auto-forward cruise flight mode (C key). */
  cruiseMode = false;
  /** When true, ground vehicle/rover owns the camera pose (B key). */
  vehicleMode = false;
  /** Current forward cruise speed in m/s (adjustable via W/S in cruiseMode). */
  cruiseSpeed = 120;
  /** Smoothed visual bank angle (rad, + = left wing down / left turn, - = right wing down). */
  cruiseBank = 0;
  /** Analog virtual thumbstick state for mobile touch controls (-1..1). */
  virtualStickX = 0;
  virtualStickY = 0;
  /** When true, skip desktop pointer-lock on canvas click (iOS Safari / mobile). */
  touchMode = false;
  private cruiseYawVel = 0;
  private cruisePitchVel = 0;
  private readonly virtualKeys = new Set<string>();
  /** M11w20f: the scripted autopilot owns the pose while this is true —
   * auto-level must not fight it. Exiting the nadir skip cone with a scripted
   * orientation up to a half-roll away from level read as a sudden clunk
   * (LEVEL_RATE yanks it back at ~3 rad/s mid-pan). main.ts sets this from
   * AutoPilot.active every frame. */
  autoLevelFrozen = false;
  /** Max auto-level correction speed, rad/s (a 180° half-roll takes ~1 s). */
  private readonly LEVEL_RATE = 3;

  private boost = false;
  private pendingYaw = 0;
  private pendingPitch = 0;
  private smoothYaw = 0;
  private smoothPitch = 0;
  /** Drop the first mousemove after pointer lock (Chromium/Windows often emits a huge spike). */
  private skipNextMove = false;
  /** Unconsumed mouse deltas feeding the flight stick. */
  private stickDx = 0;
  private stickDy = 0;
  private readonly keys = new Set<string>();
  private readonly el: HTMLElement;
  private readonly getAltitude: () => number;
  private readonly getUp: () => THREE.Vector3;

  private readonly tmpQ = new THREE.Quaternion();
  private readonly levelQ = new THREE.Quaternion();
  private readonly basisM = new THREE.Matrix4();
  private readonly AXIS_X = new THREE.Vector3(1, 0, 0);
  private readonly AXIS_Y = new THREE.Vector3(0, 1, 0);
  private readonly AXIS_Z = new THREE.Vector3(0, 0, 1);
  private readonly dir = new THREE.Vector3();
  private readonly fwd = new THREE.Vector3();
  private readonly right = new THREE.Vector3();
  private readonly zenith = new THREE.Vector3();
  private readonly rightH = new THREE.Vector3();
  private readonly upH = new THREE.Vector3();
  private readonly back = new THREE.Vector3();
  private readonly camUp = new THREE.Vector3();
  private readonly rollAxis = new THREE.Vector3();
  private readonly eastV = new THREE.Vector3();
  private readonly northV = new THREE.Vector3();
  private readonly WORLD_Y = new THREE.Vector3(0, 1, 0);

  constructor(
    el: HTMLElement,
    position: THREE.Vector3,
    lookAt: THREE.Vector3,
    getAltitude: () => number,
    getUp: () => THREE.Vector3,
  ) {
    this.el = el;
    this.getAltitude = getAltitude;
    this.getUp = getUp;
    this.camera = new THREE.PerspectiveCamera(60, 1, 1, 2e9);
    this.camera.position.copy(position);
    this.camera.lookAt(lookAt);

    // Restore saved mouse sensitivity (or optional ?sens= override)
    try {
      const saved = Number(localStorage.getItem('seamoon.mouseSens'));
      if (Number.isFinite(saved) && saved >= 0.1 && saved <= 5) {
        this.mouseSensitivity = clamp(saved, 0.2, 3.0);
      }
    } catch { /* ignore storage errors */ }
    const urlSens = Number(new URLSearchParams(location.search).get('sens'));
    if (Number.isFinite(urlSens) && urlSens > 0) {
      this.mouseSensitivity = clamp(urlSens, 0.2, 3.0);
    }

    el.addEventListener('click', () => {
      if (!this.touchMode && !this.mouseLocked) this.el.requestPointerLock?.();
    });
    document.addEventListener('pointerlockchange', () => {
      this.mouseLocked = document.pointerLockElement === this.el;
      this.skipNextMove = this.mouseLocked;
      this.stickDx = 0;
      this.stickDy = 0;
    });
    document.addEventListener('mousemove', (ev) => {
      if (!this.mouseLocked) return;
      if (this.skipNextMove) {
        this.skipNextMove = false;
        return;
      }
      // Guard against Chromium/Windows pointer-lock warp spikes
      const dx = clamp(ev.movementX, -80, 80);
      const dy = clamp(ev.movementY, -80, 80);
      if (this.stickMode || this.vehicleMode) {
        this.stickDx += dx;
        this.stickDy += dy;
        return;
      }
      // Calm, controllable base look sensitivity (~0.034 deg/px at 1.0x)
      const gain = 0.0006 * this.mouseSensitivity;
      this.smoothYaw -= dx * gain;
      this.smoothPitch -= dy * gain;
    });
    window.addEventListener('keydown', (ev) => {
      if (ev.repeat) return;
      this.keys.add(ev.code);
      if (ev.code.startsWith('Digit')) {
        const d = Number(ev.code.slice(5));
        if (d >= 1 && d <= 5) this.speedMultiplier = d;
      }
      if (ev.code === 'ShiftLeft' || ev.code === 'ShiftRight') this.boost = true;
      // R toggles auto-level in free-cam mode; in flight/vehicle mode R is reserved.
      if (ev.code === 'KeyR' && !this.stickMode && !this.vehicleMode && !this.cruiseMode) {
        this.autoLevel = !this.autoLevel;
      }
      if (ev.code.startsWith('Arrow') || ev.code === 'Space') ev.preventDefault();
    });
    window.addEventListener('keyup', (ev) => {
      this.keys.delete(ev.code);
      if (ev.code === 'ShiftLeft' || ev.code === 'ShiftRight') this.boost = false;
    });
  }

  /**
   * Pitch (fwd vs. local horizon plane, + toward zenith), bank (roll vs. the
   * leveled horizon), and heading (compass angle of fwd on the local tangent
   * plane, 0 = north, deg) — HUD/diagnostic readout.
   */
  getLookAngles(): { pitch: number; bank: number; heading: number } {
    const q = this.camera.quaternion;
    this.fwd.set(0, 0, -1).applyQuaternion(q);
    this.zenith.copy(this.getUp());
    const pitch = THREE.MathUtils.radToDeg(Math.asin(clamp(this.fwd.dot(this.zenith), -1, 1)));
    let bank = 0;
    let heading = 0;
    this.eastV.crossVectors(this.WORLD_Y, this.zenith);
    if (this.eastV.lengthSq() > 1e-8) {
      this.eastV.normalize();
      this.northV.crossVectors(this.zenith, this.eastV); // unit
      heading = THREE.MathUtils.radToDeg(
        Math.atan2(this.fwd.dot(this.eastV), this.fwd.dot(this.northV)),
      );
      if (heading < 0) heading += 360;
    }
    this.rightH.crossVectors(this.fwd, this.zenith);
    if (this.rightH.lengthSq() > 0.05) {
      this.rightH.normalize();
      this.upH.crossVectors(this.rightH, this.fwd).normalize();
      this.camUp.set(0, 1, 0).applyQuaternion(q);
      this.rollAxis.crossVectors(this.upH, this.camUp);
      bank = THREE.MathUtils.radToDeg(
        Math.atan2(this.rollAxis.dot(this.fwd), this.upH.dot(this.camUp)),
      );
    }
    return { pitch, bank, heading };
  }

  /**
   * Accumulate a view-relative rotation (radians). Feeds the same path as
   * mouse/arrow input; used by the test autopilot.
   */
  turn(yaw: number, pitch: number): void {
    this.pendingYaw += yaw;
    this.pendingPitch += pitch;
  }

  /** Adjust mouse sensitivity multiplicatively and persist to localStorage. */
  scaleMouseSensitivity(factor: number): number {
    this.mouseSensitivity = clamp(Math.round(this.mouseSensitivity * factor * 100) / 100, 0.2, 3.0);
    try {
      localStorage.setItem('seamoon.mouseSens', String(this.mouseSensitivity));
    } catch { /* ignore */ }
    return this.mouseSensitivity;
  }

  /** Drop accumulated (not yet applied) view-relative turns. */
  clearPendingTurn(): void {
    this.pendingYaw = 0;
    this.pendingPitch = 0;
    this.smoothYaw = 0;
    this.smoothPitch = 0;
  }

  /** Key-down test for the flight model / vehicle controller (keyboard + mobile virtual buttons). */
  isDown(code: string): boolean {
    return this.keys.has(code) || this.virtualKeys.has(code);
  }

  /** Press/release a virtual button key from mobile touch controls. */
  setVirtualKey(code: string, down: boolean): void {
    if (down) this.virtualKeys.add(code);
    else this.virtualKeys.delete(code);
  }

  /** Set analog virtual thumbstick axes (-1..1). */
  setVirtualStick(x: number, y: number): void {
    this.virtualStickX = clamp(x, -1, 1);
    this.virtualStickY = clamp(y, -1, 1);
  }

  /** Apply direct touch-drag look delta (px) without PointerLock (iOS Safari / Android). */
  addTouchLook(dx: number, dy: number): void {
    const cdx = clamp(dx, -90, 90);
    const cdy = clamp(dy, -90, 90);
    if (this.stickMode || this.vehicleMode) {
      this.stickDx += cdx * 1.4;
      this.stickDy += cdy * 1.4;
      return;
    }
    const gain = 0.0028 * this.mouseSensitivity;
    this.smoothYaw -= cdx * gain;
    this.smoothPitch -= cdy * gain;
  }

  /** Consume accumulated mouse look delta (used by ground vehicle orbit camera). */
  consumeLookDelta(): { dx: number; dy: number } {
    const dx = this.stickDx;
    const dy = this.stickDy;
    this.stickDx = 0;
    this.stickDy = 0;
    return { dx, dy };
  }

  /** Initialize cruise speed smoothly from current AGL altitude. */
  initCruiseSpeed(): void {
    const agl = Math.max(this.getAltitude(), 0);
    this.cruiseSpeed = clamp(agl * 0.35, 75, 1200);
    this.cruiseBank = 0;
    this.cruiseYawVel = 0;
    this.cruisePitchVel = 0;
  }

  update(dt: number): void {
    const k = this.keys;
    if (this.vehicleMode) {
      // Ground vehicle owns camera position & orientation; keep tight near plane for hood/wheels/ground.
      if (Math.abs(this.camera.near - 0.18) > 0.02) {
        this.camera.near = 0.18;
        this.camera.updateProjectionMatrix();
      }
      return;
    }
    if (this.stickMode) {
      // Flight mode: mouse/arrows deflect the stick (gentle spring-return when idle),
      // no camera motion here — FlightModel.step() owns the pose.
      const rate = 2.0 * dt;
      const d = (v: number, inc: boolean, dec: boolean) =>
        clamp(v + (inc ? rate : 0) - (dec ? rate : 0), -1, 1);
      const pitchKeys = k.has('ArrowUp') || k.has('ArrowDown');
      const rollKeys = k.has('ArrowLeft') || k.has('ArrowRight');
      const yawKeys = k.has('KeyA') || k.has('KeyD');
      if (this.mouseLocked) {
        // ~250 px of smooth mouse travel = full stick deflection at 1.0x sensitivity
        const stickGain = 0.004 * this.mouseSensitivity;
        this.ctl.pitch = clamp(this.ctl.pitch - this.stickDy * stickGain, -1, 1);
        this.ctl.roll = clamp(this.ctl.roll - this.stickDx * stickGain, -1, 1);
        this.stickDx = 0;
        this.stickDy = 0;
      }
      // Smooth spring-centering toward neutral when not holding keyboard inputs
      const decay = Math.exp(-dt * 2.2);
      if (!pitchKeys) this.ctl.pitch *= decay;
      if (!rollKeys) this.ctl.roll *= decay;
      if (!yawKeys) this.ctl.yaw *= Math.exp(-dt * 4.0);
      this.ctl.pitch = d(this.ctl.pitch, k.has('ArrowUp'), k.has('ArrowDown'));
      this.ctl.roll = d(this.ctl.roll, k.has('ArrowLeft'), k.has('ArrowRight'));
      this.ctl.yaw = d(this.ctl.yaw, k.has('KeyA'), k.has('KeyD'));
      this.currentSpeed = 0;
      return;
    }
    // ---- Airplane Cruise Auto-Forward Mode (C key) ----
    if (this.cruiseMode) {
      if (Math.abs(this.smoothYaw) > 1e-6 || Math.abs(this.smoothPitch) > 1e-6) {
        const alpha = 1 - Math.exp(-dt * 24);
        const dyaw = this.smoothYaw * alpha;
        const dpitch = this.smoothPitch * alpha;
        this.pendingYaw += dyaw;
        this.pendingPitch += dpitch;
        this.smoothYaw -= dyaw;
        this.smoothPitch -= dpitch;
      }
      const keyTurnRate = 0.95; // rad/s
      let keyYaw = -this.virtualStickX * keyTurnRate;
      let keyPitch = this.virtualStickY * keyTurnRate * 0.78;
      if (this.isDown('ArrowLeft') || this.isDown('KeyA')) keyYaw += keyTurnRate;
      if (this.isDown('ArrowRight') || this.isDown('KeyD')) keyYaw -= keyTurnRate;
      if (this.isDown('ArrowUp')) keyPitch += keyTurnRate * 0.78;
      if (this.isDown('ArrowDown')) keyPitch -= keyTurnRate * 0.78;

      // Combine mouse/touch impulse + keyboard/stick turn into smooth aerodynamic angular rates
      const mouseYawRate = dt > 1e-4 ? clamp(this.pendingYaw / dt, -2.2, 2.2) : 0;
      const mousePitchRate = dt > 1e-4 ? clamp(this.pendingPitch / dt, -1.8, 1.8) : 0;
      const targetYawRate = keyYaw + mouseYawRate;
      const targetPitchRate = keyPitch + mousePitchRate;
      const resp = 1 - Math.exp(-dt * 8.5);
      this.cruiseYawVel += (targetYawRate - this.cruiseYawVel) * resp;
      this.cruisePitchVel += (targetPitchRate - this.cruisePitchVel) * resp;
      const stepYaw = this.cruiseYawVel * dt;
      const stepPitch = this.cruisePitchVel * dt;

      const alt = Math.max(this.getAltitude(), 0);
      // Smooth throttle adjustment: W speeds up, S brakes, Shift gives afterburner boost
      const maxSpd = clamp(Math.max(2400, alt * 1.6), 2400, 1.5e6);
      if (this.isDown('KeyW')) this.cruiseSpeed = Math.min(this.cruiseSpeed * Math.exp(dt * 0.95) + 12 * dt, maxSpd);
      if (this.isDown('KeyS')) this.cruiseSpeed = Math.max(this.cruiseSpeed * Math.exp(-dt * 1.15) - 10 * dt, 18);
      const isBoost = this.boost || this.isDown('ShiftLeft') || this.isDown('ShiftRight');
      const effSpeed = this.cruiseSpeed * this.speedMultiplier * (isBoost ? 2.5 : 1);
      this.currentSpeed = effSpeed;

      // Coordinated aircraft bank INTO the turn:
      // In Three.js camera space (-Z forward, +Z backward), positive rotation around +Z
      // lowers the left wing (-X) and raises the right wing (+X) -> LEFT BANK for LEFT turn (+yawVel)!
      const targetBank = clamp(this.cruiseYawVel * 0.58, -0.78, 0.78); // up to ~45 deg bank into turn
      this.cruiseBank += (targetBank - this.cruiseBank) * (1 - Math.exp(-dt * 5.5));

      // Apply yaw around local zenith + pitch around local horizontal right, then apply coordinated bank!
      const q = this.camera.quaternion;
      this.fwd.set(0, 0, -1).applyQuaternion(q);
      this.zenith.copy(this.getUp()).normalize();
      if (this.zenith.lengthSq() > 0.5) {
        if (Math.abs(stepYaw) > 1e-6) {
          this.tmpQ.setFromAxisAngle(this.zenith, stepYaw);
          this.fwd.applyQuaternion(this.tmpQ).normalize();
        }
        this.rightH.crossVectors(this.fwd, this.zenith);
        if (this.rightH.lengthSq() > 1e-4) {
          this.rightH.normalize();
          if (Math.abs(stepPitch) > 1e-6) {
            const curPitch = Math.asin(clamp(this.fwd.dot(this.zenith), -1, 1));
            const nextPitch = clamp(curPitch + stepPitch, -1.42, 1.42);
            const dp = nextPitch - curPitch;
            this.tmpQ.setFromAxisAngle(this.rightH, dp);
            this.fwd.applyQuaternion(this.tmpQ).normalize();
          }
          this.upH.crossVectors(this.rightH, this.fwd).normalize();
          this.back.copy(this.fwd).negate();
          this.basisM.makeBasis(this.rightH, this.upH, this.back);
          q.setFromRotationMatrix(this.basisM);
          if (Math.abs(this.cruiseBank) > 1e-4) {
            this.tmpQ.setFromAxisAngle(this.AXIS_Z, this.cruiseBank);
            q.multiply(this.tmpQ);
          }
          q.normalize();
        }
      }
      this.pendingYaw = 0;
      this.pendingPitch = 0;

      // Always glide forward along nose direction + optional Q/E altitude trim
      this.camera.position.addScaledVector(this.fwd, effSpeed * dt);
      if (this.zenith.lengthSq() > 0.5) {
        const trimSpd = clamp(effSpeed * 0.35, 10, 800);
        if (this.isDown('KeyE')) this.camera.position.addScaledVector(this.zenith, trimSpd * dt);
        if (this.isDown('KeyQ')) this.camera.position.addScaledVector(this.zenith, -trimSpd * dt);
      }

      const nearCap = alt < 26000 ? this.nearCapAlt * 0.4 : Infinity;
      const near = clamp(Math.min(alt * 0.08, nearCap), 0.18, 5e3);
      if (Math.abs(near - this.camera.near) / near > 0.15) {
        this.camera.near = near;
        this.camera.updateProjectionMatrix();
      }
      return;
    }

    // Smoothly drain mouse look impulse (responsive ~25 ms tau, removes high-DPI jitter)
    if (Math.abs(this.smoothYaw) > 1e-6 || Math.abs(this.smoothPitch) > 1e-6) {
      const alpha = 1 - Math.exp(-dt * 42);
      const dyaw = this.smoothYaw * alpha;
      const dpitch = this.smoothPitch * alpha;
      this.pendingYaw += dyaw;
      this.pendingPitch += dpitch;
      this.smoothYaw -= dyaw;
      this.smoothPitch -= dpitch;
    }
    // Arrow keys feed the same accumulator as the mouse.
    const turn = 1.2 * dt;
    if (k.has('ArrowLeft')) this.pendingYaw += turn;
    if (k.has('ArrowRight')) this.pendingYaw -= turn;
    if (k.has('ArrowUp')) this.pendingPitch += turn;
    if (k.has('ArrowDown')) this.pendingPitch -= turn;

    // View-relative rotation: post-multiplying rotates in the camera LOCAL
    // frame — "left" is around your own head-up axis, "up" around your own
    // right axis. Degenerates nowhere (quaternion composition).
    const q = this.camera.quaternion;
    if (this.pendingYaw !== 0) {
      this.tmpQ.setFromAxisAngle(this.AXIS_Y, this.pendingYaw);
      q.multiply(this.tmpQ);
    }
    if (this.pendingPitch !== 0) {
      this.tmpQ.setFromAxisAngle(this.AXIS_X, this.pendingPitch);
      q.multiply(this.tmpQ);
    }
    this.pendingYaw = 0;
    this.pendingPitch = 0;
    q.normalize();

    // Auto-level: remove accumulated roll against the local zenith while
    // keeping the forward direction exactly fixed. Skipped when fwd is within
    // ~13° of the zenith/nadir: the leveled frame is near-degenerate there
    // (rightH -> 0) and the slerp would orbit the camera around the zenith
    // instead of letting it pass through. The zenith comes from a provider
    // because with a floating origin camera.position is frame-relative.
    //
    // Rate-limited: pitching THROUGH the zenith/nadir inherently leaves the
    // camera 180° inverted relative to the horizon, so the level target right
    // after exiting the skip cone can be a full half-roll away. Applying that
    // with a plain exponential slerp reads as a sudden "clunk" flip; capping
    // the correction speed turns it into a smooth deliberate roll while small
    // errors still settle quickly.
    this.fwd.set(0, 0, -1).applyQuaternion(q);
    this.zenith.copy(this.getUp()).normalize();
    const hasZenith = this.zenith.lengthSq() > 0.5;
    if (hasZenith && this.autoLevel && !this.autoLevelFrozen) {
      this.rightH.crossVectors(this.fwd, this.zenith);
      if (this.rightH.lengthSq() > 0.05) {
        this.rightH.normalize();
        this.upH.crossVectors(this.rightH, this.fwd); // unit, orthonormal
        this.back.copy(this.fwd).negate();
        this.basisM.makeBasis(this.rightH, this.upH, this.back);
        this.levelQ.setFromRotationMatrix(this.basisM);
        const err = 2 * Math.acos(clamp(Math.abs(q.dot(this.levelQ)), 0, 1));
        if (err > 1e-4) {
          const t = Math.min(1, (this.LEVEL_RATE * dt) / err);
          q.slerp(this.levelQ, t);
        }
      }
    }

    // Movement basis: forward/right from the (leveled) attitude, vertical
    // (Q/E) from the planet's radial direction — "up" means away from center.
    this.fwd.set(0, 0, -1).applyQuaternion(q);
    this.right.set(1, 0, 0).applyQuaternion(q);

    this.dir.set(0, 0, 0);
    if (this.isDown('KeyW')) this.dir.add(this.fwd);
    if (this.isDown('KeyS')) this.dir.sub(this.fwd);
    if (this.isDown('KeyD')) this.dir.add(this.right);
    if (this.isDown('KeyA')) this.dir.sub(this.right);
    if (Math.abs(this.virtualStickY) > 1e-3) this.dir.addScaledVector(this.fwd, this.virtualStickY);
    if (Math.abs(this.virtualStickX) > 1e-3) this.dir.addScaledVector(this.right, this.virtualStickX);
    if (hasZenith) {
      if (this.isDown('KeyE')) this.dir.add(this.zenith);
      if (this.isDown('KeyQ')) this.dir.sub(this.zenith);
    }

    const alt = Math.max(this.getAltitude(), 0);
    const isBoost = this.boost || this.isDown('ShiftLeft') || this.isDown('ShiftRight');
    const dirLen = this.dir.length();
    const analogScale = Math.min(dirLen, 1);
    const speed = clamp(alt * 0.4, 8, 1e6) * this.speedMultiplier * (isBoost ? 8 : 1) * analogScale;
    this.currentSpeed = dirLen > 1e-3 ? speed : 0;
    if (dirLen > 1e-3) {
      this.camera.position.addScaledVector(this.dir.divideScalar(dirLen), speed * dt);
    }

    // Reversed-Z gives millimeter precision even with near=0.18 m, so using true
    // terrain AGL clearance lets you fly right down to pebbles & ground without clipping!
    const nearCap = alt < 26000 ? this.nearCapAlt * 0.4 : Infinity;
    const near = clamp(Math.min(alt * 0.08, nearCap), 0.18, 5e3);
    if (Math.abs(near - this.camera.near) / near > 0.15) {
      this.camera.near = near;
      this.camera.updateProjectionMatrix();
    }
  }
}
