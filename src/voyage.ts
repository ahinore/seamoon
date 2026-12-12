import * as THREE from 'three';
import { EARTH, MOON, type BodyFrame } from './frames';
import { terrainHeight } from './terrain';
import { moonHeight } from './moon';
import type { CameraRig } from './cameraRig';
import type { WorldOrigin } from './world';

const clamp01 = (x: number): number => (x < 0 ? 0 : x > 1 ? 1 : x);
const smooth5 = (t: number): number => {
  const x = clamp01(t);
  return x * x * x * (x * (x * 6 - 15) + 10);
};
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const logLerp = (a: number, b: number, t: number): number => {
  const la = Math.log(Math.max(a, 1));
  const lb = Math.log(Math.max(b, 1));
  return Math.exp(la + (lb - la) * clamp01(t));
};

function surfaceHeightAt(body: BodyFrame, u: THREE.Vector3): number {
  if (body.name === 'moon') return moonHeight(u.x, u.y, u.z, 0);
  return Math.max(terrainHeight(u.x, u.y, u.z, 0), 0);
}

/**
 * Find a scenic landing unit-direction on `dest` where `origin` sits at ~24–28 deg
 * above the local horizon (so landing automatically frames the departure body high
 * above the destination horizon!). On Earth, actively searches for solid coastal/land
 * terrain rather than open ocean.
 */
function pickScenicLandingDir(dest: BodyFrame, origin: BodyFrame): THREE.Vector3 {
  const toOrigin = origin.center.clone().sub(dest.center).normalize();
  const ref = Math.abs(toOrigin.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const t1 = new THREE.Vector3().crossVectors(ref, toOrigin).normalize();
  const t2 = new THREE.Vector3().crossVectors(toOrigin, t1).normalize();

  // Target elevation of `origin` above destination horizon: ~26 deg -> sin(26°) ≈ 0.438
  const targetSin = Math.sin(26 * Math.PI / 180);
  const cosRing = Math.sqrt(1 - targetSin * targetSin);

  if (dest.name === 'moon') {
    // Pick a visually striking cratered sunlit highland where Earth hangs ~26° above the horizon
    let bestDir = toOrigin.clone().multiplyScalar(targetSin).addScaledVector(t1, cosRing).normalize();
    let bestScore = -1e9;
    const cand = new THREE.Vector3();
    for (let i = 0; i < 36; i++) {
      const a = (i / 36) * Math.PI * 2;
      cand
        .copy(toOrigin).multiplyScalar(targetSin)
        .addScaledVector(t1, Math.cos(a) * cosRing)
        .addScaledVector(t2, Math.sin(a) * cosRing)
        .normalize();
      const h = moonHeight(cand.x, cand.y, cand.z, 0);
      // Favor sunlit/mid-latitude crater highlands (avoid extreme poles)
      const score = (h > -500 && h < 2200 ? 30 : 0) + (1 - Math.abs(cand.y)) * 15 + cand.z * 12;
      if (score > bestScore) {
        bestScore = score;
        bestDir.copy(cand);
      }
    }
    return bestDir;
  }

  // Destination is Earth: search ring of ~20–30° Moon elevation for scenic sunlit coastal/mountain land!
  let bestDir = toOrigin.clone().multiplyScalar(targetSin).addScaledVector(t2, cosRing).normalize();
  let bestScore = -1e9;
  const cand = new THREE.Vector3();
  const elevs = [20, 24, 28, 17, 31];
  for (const elevDeg of elevs) {
    const sE = Math.sin(elevDeg * Math.PI / 180);
    const cE = Math.cos(elevDeg * Math.PI / 180);
    for (let i = 0; i < 72; i++) {
      const a = (i / 72) * Math.PI * 2;
      cand
        .copy(toOrigin).multiplyScalar(sE)
        .addScaledVector(t1, Math.cos(a) * cE)
        .addScaledVector(t2, Math.sin(a) * cE)
        .normalize();
      const h = terrainHeight(cand.x, cand.y, cand.z, 0);
      if (h < 15 || h > 900) continue; // solid land, not underwater or vertical mountain peak
      // Check daytime/golden-hour sunlight (default sunDir ≈ normalize(0.1, 0.35, 0.93))
      const sunDot = cand.x * 0.1 + cand.y * 0.35 + cand.z * 0.93;
      const sunScore = sunDot > 0.10 ? 45 - Math.abs(sunDot - 0.38) * 35 : -30;
      const score = sunScore + (h < 280 ? 20 : 8) - Math.abs(elevDeg - 25) * 1.5;
      if (score > bestScore) {
        bestScore = score;
        bestDir.copy(cand);
      }
    }
  }
  return bestDir;
}

/**
 * Seamless 5-Stage Cinematic Earth <-> Moon Automated Voyage (P key).
 *
 *  Stage 1 (0..10 s)  : Scenic horizontal flight over departure surface while climbing smoothly
 *  Stage 2 (10..21 s) : Pull back to ~2.5x planet radius & gaze back at the entire departure globe
 *  Stage 3 (21..34 s) : Turn toward destination body & warp seamlessly across 384,400 km
 *  Stage 4 (34..44 s) : Logarithmic approach & descent down to 85 m AGL over scenic landing spot
 *  Stage 5 (44..48 s) : Level off & gently tilt upward (+13°) framing the departure body in the sky -> Stop!
 */
export class AutoVoyage {
  active = false;
  originBody: BodyFrame = EARTH;
  destBody: BodyFrame = MOON;

  private elapsed = 0;
  readonly totalDuration = 48; // seconds

  // Captured departure state (stored body-relative so live Moon orbit stays exact!)
  private startRelDir = new THREE.Vector3(0, 1, 0);
  private startAltM = 100;
  private startFwd = new THREE.Vector3(0, 0, -1);
  private startQ = new THREE.Quaternion();
  private cruiseTangent = new THREE.Vector3(1, 0, 0);

  // Pullback overview anchor (unit direction from originBody center & altitude)
  private overviewDir = new THREE.Vector3(0, 1, 0);
  private overviewAltM = 16_000_000;

  // Arrival approach & landing anchor (unit direction on destBody)
  private approachDir = new THREE.Vector3(0, 1, 0);
  private approachAltM = 4_000_000;
  private landDir = new THREE.Vector3(0, 1, 0);
  private landFinalAltM = 85; // AGL

  // Scratch vectors & quaternions
  private readonly _p = new THREE.Vector3();
  private readonly _pPrev = new THREE.Vector3();
  private readonly _p1 = new THREE.Vector3();
  private readonly _p2 = new THREE.Vector3();
  private readonly _dir = new THREE.Vector3();
  private readonly _up = new THREE.Vector3();
  private readonly _fwd = new THREE.Vector3();
  private readonly _right = new THREE.Vector3();
  private readonly _camUp = new THREE.Vector3();
  private readonly _back = new THREE.Vector3();
  private readonly _m = new THREE.Matrix4();
  private readonly _qA = new THREE.Quaternion();
  private readonly _qB = new THREE.Quaternion();
  private readonly _qOut = new THREE.Quaternion();

  private hasPrevPos = false;

  /** Start a seamless automated voyage from current nearest body to the other body. */
  start(
    absCam: THREE.Vector3,
    camera: THREE.PerspectiveCamera,
    nearBody: 'earth' | 'moon',
  ): void {
    this.active = true;
    this.elapsed = 0;
    this.hasPrevPos = false;
    this.originBody = nearBody === 'moon' ? MOON : EARTH;
    this.destBody = nearBody === 'moon' ? EARTH : MOON;

    // 1. Capture exact departure pose relative to originBody
    const relStart = absCam.clone().sub(this.originBody.center);
    const startR = relStart.length();
    this.startRelDir.copy(relStart).divideScalar(Math.max(startR, 1));
    const surfH = surfaceHeightAt(this.originBody, this.startRelDir);
    this.startAltM = Math.max(startR - (this.originBody.radius + surfH), 12);
    this.startQ.copy(camera.quaternion);
    camera.getWorldDirection(this.startFwd);

    // Horizontal glide direction along current facing (projected onto local tangent plane)
    this.cruiseTangent.copy(this.startFwd)
      .addScaledVector(this.startRelDir, -this.startFwd.dot(this.startRelDir));
    if (this.cruiseTangent.lengthSq() < 1e-4) {
      const toDest = this.destBody.center.clone().sub(this.originBody.center).normalize();
      this.cruiseTangent.copy(toDest)
        .addScaledVector(this.startRelDir, -toDest.dot(this.startRelDir));
    }
    if (this.cruiseTangent.lengthSq() < 1e-4) {
      this.cruiseTangent.set(1, 0, 0).cross(this.startRelDir);
    }
    this.cruiseTangent.normalize();

    // 2. Pullback whole-planet showcase direction: curve gently ~28 deg from start toward sunlit side / destination
    const toDestUnit = this.destBody.center.clone().sub(this.originBody.center).normalize();
    const sunApprox = new THREE.Vector3(0.1, 0.35, 0.93).normalize();
    this.overviewDir
      .copy(this.startRelDir).multiplyScalar(0.65)
      .addScaledVector(this.cruiseTangent, 0.35)
      .addScaledVector(sunApprox, 0.28)
      .addScaledVector(toDestUnit, 0.18)
      .normalize();
    this.overviewAltM = this.originBody.radius * 2.55;

    // 3. Scenic landing spot on destination facing back toward originBody (~26° elevation!)
    this.landDir.copy(pickScenicLandingDir(this.destBody, this.originBody));
    this.landFinalAltM = 85;

    // 4. High-altitude approach staging point slightly offset from landing spot toward originBody
    const toOriginUnit = this.originBody.center.clone().sub(this.destBody.center).normalize();
    this.approachDir
      .copy(this.landDir).multiplyScalar(0.75)
      .addScaledVector(toOriginUnit, 0.40)
      .normalize();
    this.approachAltM = this.destBody.radius * 1.95;
  }

  stop(): void {
    this.active = false;
  }

  /** Build a zero-bank camera quaternion looking along `fwd` with local zenith `up`. */
  private lookBasis(fwd: THREE.Vector3, up: THREE.Vector3, outQ: THREE.Quaternion): THREE.Quaternion {
    this._fwd.copy(fwd).normalize();
    this._right.crossVectors(this._fwd, up);
    if (this._right.lengthSq() < 1e-6) {
      const fallback = Math.abs(this._fwd.y) < 0.9 ? this._camUp.set(0, 1, 0) : this._camUp.set(1, 0, 0);
      this._right.crossVectors(this._fwd, fallback);
    }
    this._right.normalize();
    this._camUp.crossVectors(this._right, this._fwd).normalize();
    this._back.copy(this._fwd).negate();
    this._m.makeBasis(this._right, this._camUp, this._back);
    return outQ.setFromRotationMatrix(this._m);
  }

  /** Jump directly to a normalized progress [0..1] (diagnostic / preview helper). */
  seekProgress(frac: number): void {
    this.elapsed = clamp01(frac) * this.totalDuration;
    this.hasPrevPos = false;
  }

  /** Step the voyage; returns true while active, false once completed at destination. */
  step(dt: number, rig: CameraRig, world: WorldOrigin, absCamOut: THREE.Vector3): boolean {
    if (!this.active) return false;
    this.elapsed = Math.min(this.elapsed + dt, this.totalDuration);
    const t = this.elapsed;

    // Stage boundaries (seconds)
    const T1 = 10; // Stage 1: Horizontal scenic climb over departure surface
    const T2 = 21; // Stage 2: Pullback to whole-planet view of departure body
    const T3 = 34; // Stage 3: Deep-space cruise to destination body
    const T4 = 44; // Stage 4: Logarithmic descent to destination landing site
    const T5 = 48; // Stage 5: Final flare & look-up framing departure body in sky

    const origC = this.originBody.center;
    const destC = this.destBody.center;
    const origR = this.originBody.radius;
    const destR = this.destBody.radius;

    // Compute key anchor world positions dynamically from LIVE body centers
    const climbEndArc = this.originBody.name === 'earth' ? 0.011 : 0.024; // ~70 km Earth / ~42 km Moon horizontal glide
    const climbEndDir = this._p1
      .copy(this.startRelDir).multiplyScalar(Math.cos(climbEndArc))
      .addScaledVector(this.cruiseTangent, Math.sin(climbEndArc))
      .normalize();
    const climbEndGroundH = surfaceHeightAt(this.originBody, climbEndDir);
    const climbEndAlt = Math.max(this.originBody.name === 'earth' ? 14_000 : 7_500, this.startAltM * 2);
    const overviewEndPos = this._p2.copy(origC).addScaledVector(this.overviewDir, origR + this.overviewAltM * 1.08);

    const landSurfH = surfaceHeightAt(this.destBody, this.landDir);
    const landAbsPos = new THREE.Vector3()
      .copy(destC)
      .addScaledVector(this.landDir, destR + landSurfH + this.landFinalAltM);

    // Helper: camera at `pos` facing originBody's exact azimuth tilted to `elevDeg` above local horizon
    const buildOriginAzLookQ = (pos: THREE.Vector3, elevDeg: number, outQ: THREE.Quaternion): THREE.Quaternion => {
      const upD = pos.clone().sub(destC).normalize();
      const toOrig = origC.clone().sub(pos).normalize();
      const horiz = toOrig.clone().addScaledVector(upD, -toOrig.dot(upD));
      if (horiz.lengthSq() > 1e-6) horiz.normalize();
      else horiz.set(1, 0, 0).cross(upD).normalize();
      const elevRad = elevDeg * Math.PI / 180;
      const f = horiz.multiplyScalar(Math.cos(elevRad)).addScaledVector(upD, Math.sin(elevRad)).normalize();
      return this.lookBasis(f, upD, outQ);
    };

    if (t < T1) {
      // ---- STAGE 1: Horizontal glide across surface while smoothly gaining altitude ----
      const u = t / T1;
      const sHoriz = smooth5(u);
      const sAlt = smooth5(Math.pow(u, 1.15));
      const arc = climbEndArc * sHoriz;
      this._dir
        .copy(this.startRelDir).multiplyScalar(Math.cos(arc))
        .addScaledVector(this.cruiseTangent, Math.sin(arc))
        .normalize();
      const groundH = surfaceHeightAt(this.originBody, this._dir);
      const altAgl = logLerp(Math.max(this.startAltM, 15), climbEndAlt, sAlt);
      this._p.copy(origC).addScaledVector(this._dir, origR + groundH + altAgl);

      // Camera looks smoothly forward along the horizontal glide with a gentle scenic pitch (-4° -> +6°)
      const tanFwd = this._up
        .copy(this.cruiseTangent).multiplyScalar(Math.cos(arc))
        .addScaledVector(this.startRelDir, -Math.sin(arc))
        .normalize();
      const pitchRad = lerp(-0.06, 0.08, sHoriz);
      const lookFwd = tanFwd.multiplyScalar(Math.cos(pitchRad)).addScaledVector(this._dir, Math.sin(pitchRad)).normalize();
      this.lookBasis(lookFwd, this._dir, this._qB);
      this._qOut.copy(this.startQ).slerp(this._qB, smooth5(Math.min(u * 2.5, 1)));
    } else if (t < T2) {
      // ---- STAGE 2: Pull back into space & frame the ENTIRE departure planet! ----
      const u = (t - T1) / (T2 - T1);
      const sPos = smooth5(Math.min(u / 0.85, 1));
      const sDrift = smooth5(u);
      this._dir.copy(climbEndDir).lerp(this.overviewDir, sPos).normalize();
      const alt = logLerp(climbEndAlt, this.overviewAltM * lerp(1.0, 1.08, sDrift), sPos);
      this._p.copy(origC).addScaledVector(this._dir, origR + climbEndGroundH * (1 - sPos) + alt);

      // Smoothly pan camera back to gaze at the whole departure planet!
      const tanEnd = this._up
        .copy(this.cruiseTangent).multiplyScalar(Math.cos(climbEndArc))
        .addScaledVector(this.startRelDir, -Math.sin(climbEndArc))
        .normalize();
      const startStage2Fwd = tanEnd.multiplyScalar(Math.cos(0.08)).addScaledVector(climbEndDir, Math.sin(0.08)).normalize();
      this.lookBasis(startStage2Fwd, climbEndDir, this._qA);

      const toOriginCenter = origC.clone().sub(this._p).normalize();
      this.lookBasis(toOriginCenter, new THREE.Vector3(0, 1, 0), this._qB);
      this._qOut.copy(this._qA).slerp(this._qB, smooth5(Math.min(u * 1.45, 1)));
    } else if (t < T3) {
      // ---- STAGE 3: Turn toward destination & cruise seamlessly across Earth–Moon space! ----
      const u = (t - T2) / (T3 - T2);
      const s = smooth5(u);
      const startPt = overviewEndPos.clone();
      const endPt = new THREE.Vector3().copy(destC).addScaledVector(this.approachDir, destR + this.approachAltM);

      // Slight graceful arc out of the straight line for cinematic parallax
      const chord = endPt.clone().sub(startPt);
      const side = new THREE.Vector3(0, 1, 0).cross(chord).normalize();
      const arcBump = Math.sin(s * Math.PI) * chord.length() * 0.045;
      this._p.copy(startPt).lerp(endPt, s).addScaledVector(side, arcBump);

      // Smoothly slew camera from departing planet -> destination planet during first 36% of transit!
      const toOriginCenter = origC.clone().sub(this._p).normalize();
      const toDestCenter = destC.clone().sub(this._p).normalize();
      this.lookBasis(toOriginCenter, new THREE.Vector3(0, 1, 0), this._qA);
      this.lookBasis(toDestCenter, new THREE.Vector3(0, 1, 0), this._qB);
      const slew = smooth5(Math.min(u / 0.36, 1));
      this._qOut.copy(this._qA).slerp(this._qB, slew);
    } else if (t < T4) {
      // ---- STAGE 4: Logarithmic scenic descent to destination landing spot ----
      const u = (t - T3) / (T4 - T3);
      const sPos = smooth5(u);
      this._dir.copy(this.approachDir).lerp(this.landDir, sPos).normalize();
      const groundH = surfaceHeightAt(this.destBody, this._dir);
      const altAgl = logLerp(this.approachAltM, this.landFinalAltM, sPos);
      this._p.copy(destC).addScaledVector(this._dir, destR + groundH * sPos + altAgl);

      // Smooth transition: gazing at destination globe -> approaching landing terrain -> horizon facing originBody
      const toDest = destC.clone().sub(this._p).normalize();
      this.lookBasis(toDest, new THREE.Vector3(0, 1, 0), this._qA);

      const toLandHoriz = landAbsPos.clone().sub(this._p);
      if (toLandHoriz.lengthSq() > 100) toLandHoriz.normalize();
      else toLandHoriz.copy(origC).sub(this._p).normalize();
      this.lookBasis(toLandHoriz, this._dir, this._qB);

      if (u < 0.65) {
        this._qOut.copy(this._qA).slerp(this._qB, smooth5(u / 0.65));
      } else {
        buildOriginAzLookQ(this._p, -4, this._qA);
        this._qOut.copy(this._qB).slerp(this._qA, smooth5((u - 0.65) / 0.35));
      }
    } else {
      // ---- STAGE 5: Settle smoothly at 85 m AGL & tilt gently upward (+13°) to gaze at the departure body! ----
      const u = (t - T4) / (T5 - T4);
      const s = smooth5(u);
      this._p.copy(landAbsPos);
      buildOriginAzLookQ(this._p, lerp(-4, 13, s), this._qOut);
    }

    // Estimate instantaneous travel speed for HUD readout
    if (this.hasPrevPos && dt > 1e-4) {
      rig.currentSpeed = this._p.distanceTo(this._pPrev) / dt;
    } else {
      rig.currentSpeed = 0;
    }
    this._pPrev.copy(this._p);
    this.hasPrevPos = true;

    // Apply pose to camera (frame-relative to floating origin!)
    absCamOut.copy(this._p);
    rig.camera.position.copy(this._p).sub(world.origin);
    rig.camera.quaternion.copy(this._qOut);

    // Maintain crisp AGL-aware near clipping plane throughout the entire 384,400 km voyage!
    const distOrig = this._p.distanceTo(origC) - origR;
    const distDest = this._p.distanceTo(destC) - destR;
    const minSurfaceAlt = Math.max(Math.min(distOrig, distDest), 0);
    const near = Math.min(Math.max(minSurfaceAlt * 0.08, 0.2), 5e3);
    if (Math.abs(near - rig.camera.near) / near > 0.15) {
      rig.camera.near = near;
      rig.camera.updateProjectionMatrix();
    }

    if (this.elapsed >= this.totalDuration) {
      this.active = false;
      rig.currentSpeed = 0;
      rig.clearPendingTurn();
      return false;
    }
    return true;
  }

  statusLine(): string {
    const route = this.originBody.name === 'earth' ? '地球 → 月' : '月 → 地球';
    const pct = Math.round((this.elapsed / this.totalDuration) * 100);
    let phase = '5/5 着陸・見上げ完了';
    if (this.elapsed < 10) phase = '1/5 地表水平飛行・上昇中';
    else if (this.elapsed < 21) phase = '2/5 天体全体像ビュー';
    else if (this.elapsed < 34) phase = '3/5 惑星間航行中';
    else if (this.elapsed < 44) phase = '4/5 目的天体へ降下中';
    return `AUTO VOYAGE [${route}]  ${phase} (${pct}%)  [Pで中断]`;
  }
}
