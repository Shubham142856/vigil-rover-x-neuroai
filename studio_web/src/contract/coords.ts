import * as THREE from "three";
import type { QuatXYZW, Vec3 } from "./types";

/**
 * Exact proper right-handed basis transformation (det = +1) between:
 *   PyBullet Z-up:  +X forward, +Y left, +Z up
 *   Three.js Y-up:  +X forward, +Y up,   +Z right
 * Maps (x, y, z)_pb -> (x, z, -y)_three with zero mirror reflection.
 */
export function pbPosToThree(pos: Vec3, target = new THREE.Vector3()): THREE.Vector3 {
  return target.set(pos[0], pos[2], -pos[1]);
}

export function threePosToPb(v: THREE.Vector3): Vec3 {
  return [v.x, -v.z, v.y];
}

export function pbHalfExtentsToThreeSize(half: Vec3): Vec3 {
  // Extents are unsigned half-lengths along mapped axes: (hx, hz, hy) * 2
  return [half[0] * 2, half[2] * 2, half[1] * 2];
}

export function pbQuatToThree(q: QuatXYZW, target = new THREE.Quaternion()): THREE.Quaternion {
  // Conjugating an axis-angle quaternion under M(x, y, z) = (x, z, -y) transforms the vector part directly
  return target.set(q[0], q[2], -q[1], q[3]).normalize();
}

export function pbYawToThreeQuat(yawRad: number, target = new THREE.Quaternion()): THREE.Quaternion {
  return target.setFromAxisAngle(new THREE.Vector3(0, 1, 0), yawRad);
}

export function pbVelToThree(vel: Vec3, target = new THREE.Vector3()): THREE.Vector3 {
  return target.set(vel[0], vel[2], -vel[1]);
}

export function formatMaybe(val: number | null | undefined, digits = 2, suffix = ""): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
  return `${val.toFixed(digits)}${suffix}`;
}

/**
 * Ensures either pre-prefixed data URIs (replay PNGs) or raw backend base64 strings
 * (live PyBullet JPEGs) resolve to a valid HTMLImageElement src.
 */
export function normalizeImageDataUri(
  raw: string | null | undefined,
  mime = "image/jpeg"
): string | null {
  if (!raw) return null;
  return raw.startsWith("data:") ? raw : `data:${mime};base64,${raw}`;
}

/**
 * Validates that a scene or telemetry goal coordinate pair contains finite numbers
 * before projecting into Three.js space (e.g., chicane_slalom sets goal_x=null).
 */
export function hasFiniteGoal(
  goal: readonly [number | null | undefined, number | null | undefined] | null | undefined
): goal is [number, number] {
  return Boolean(
    goal &&
      typeof goal[0] === "number" &&
      Number.isFinite(goal[0]) &&
      typeof goal[1] === "number" &&
      Number.isFinite(goal[1])
  );
}
