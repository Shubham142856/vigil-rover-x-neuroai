import { describe, expect, it } from "vitest";
import * as THREE from "three";
import {
  formatMaybe,
  hasFiniteGoal,
  normalizeImageDataUri,
  pbHalfExtentsToThreeSize,
  pbPosToThree,
  pbQuatToThree,
  threePosToPb,
} from "./coords";

describe("PyBullet <-> Three.js proper rotation mapping", () => {
  it("preserves axis mapping (x, y, z)_pb -> (x, z, -y)_three losslessly", () => {
    const pb: [number, number, number] = [1.25, -0.45, 0.14];
    const t = pbPosToThree(pb);
    expect(t.x).toBeCloseTo(1.25, 6);
    expect(t.y).toBeCloseTo(0.14, 6);
    expect(t.z).toBeCloseTo(0.45, 6);

    const roundtrip = threePosToPb(t);
    expect(roundtrip[0]).toBeCloseTo(pb[0], 6);
    expect(roundtrip[1]).toBeCloseTo(pb[1], 6);
    expect(roundtrip[2]).toBeCloseTo(pb[2], 6);
  });

  it("maps +Z_pb yaw quaternion to proper +Y_three CCW rotation", () => {
    const yaw = Math.PI / 2;
    const qPb: [number, number, number, number] = [0, 0, Math.sin(yaw / 2), Math.cos(yaw / 2)];
    const qThree = pbQuatToThree(qPb);
    // Forward +X rotated +90 deg CCW around +Z_pb = +Y_pb = -Z_three
    const v = new THREE.Vector3(1, 0, 0).applyQuaternion(qThree);
    expect(v.x).toBeCloseTo(0, 5);
    expect(v.y).toBeCloseTo(0, 5);
    expect(v.z).toBeCloseTo(-1, 5);
  });

  it("doubles half extents cleanly along mapped axes", () => {
    const size = pbHalfExtentsToThreeSize([0.10, 0.08, 0.05]);
    expect(size).toEqual([0.20, 0.10, 0.16]);
  });

  it("renders unavailable telemetry strictly as N/A", () => {
    expect(formatMaybe(null, 2, " m")).toBe("N/A");
    expect(formatMaybe(undefined, 2)).toBe("N/A");
    expect(formatMaybe(1.234, 2, " m")).toBe("1.23 m");
  });

  it("normalizes raw backend JPEG base64 and preserves prefixed URIs", () => {
    expect(normalizeImageDataUri(null)).toBeNull();
    expect(normalizeImageDataUri("/9j/4AAQ")).toBe("data:image/jpeg;base64,/9j/4AAQ");
    expect(normalizeImageDataUri("data:image/png;base64,iVBOR")).toBe("data:image/png;base64,iVBOR");
  });

  it("guards null chicane goal coordinates while accepting finite pairs", () => {
    expect(hasFiniteGoal([null, 0])).toBe(false);
    expect(hasFiniteGoal([0.6, 0.0])).toBe(true);
  });
});
