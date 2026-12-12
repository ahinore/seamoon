import * as THREE from 'three';
import { ATMOSPHERE_TOP, AtmosphereLUTs } from './atmosphereLut';

export { ATMOSPHERE_TOP, AtmosphereLUTs };

/**
 * Shared atmosphere state uniforms (single source of truth for sun direction,
 * floating origin, and camera state). Retained for compatibility with
 * materials, flight, and main loop while the actual sky/aerial scattering
 * now runs through Hillaire (2020) physical LUTs in AtmosphereLUTs.
 */
export interface AtmosphereUniforms {
  uSunDir: { value: THREE.Vector3 };
  uPlanetR: { value: number };
  uAtmoR: { value: number };
  uCamPos: { value: THREE.Vector3 };
  uOrigin: { value: THREE.Vector3 };
  uCamUp: { value: THREE.Vector3 };
  uCamAltKm: { value: number };
  uSunIntensity: { value: number };
}

export function makeAtmosphereUniforms(planetR: number): AtmosphereUniforms {
  return {
    uSunDir: { value: new THREE.Vector3(0.1, 0.35, 0.93).normalize() },
    uPlanetR: { value: planetR },
    uAtmoR: { value: planetR + ATMOSPHERE_TOP },
    uCamPos: { value: new THREE.Vector3() },
    uOrigin: { value: new THREE.Vector3() },
    uCamUp: { value: new THREE.Vector3(0, 1, 0) },
    uCamAltKm: { value: 0.01 },
    uSunIntensity: { value: 18.0 },
  };
}
