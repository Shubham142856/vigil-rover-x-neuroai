import * as THREE from "three";
import type { AssetLibrary } from "../assets";
import type { BuiltEnvironment } from "./urbanCampus";

/**
 * Secondary Industrial Warehouse Environment (lazy-loaded when user switches to warehouse scenes).
 * High-ceiling structural steel hall, weathered concrete floor, pallet racks, containers, and overhead LED bays.
 */
export async function buildIndustrialWarehouseEnvironment(assets: AssetLibrary): Promise<BuiltEnvironment> {
  const root = new THREE.Group();
  root.name = "industrial_warehouse_environment";

  const [concrete, metal, wood] = await Promise.all([
    assets.loadPbrSet("concrete_floor_02", 14, 14),
    assets.loadPbrSet("metal_plate", 4, 2),
    assets.loadPbrSet("wood_planks", 2, 2),
  ]);

  const disposables: { dispose(): void }[] = [];
  const reg = <T extends { dispose(): void }>(x: T): T => {
    disposables.push(x);
    return x;
  };

  const floorMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0xd1d5db,
      map: concrete.map,
      normalMap: concrete.normalMap,
      roughnessMap: concrete.roughnessMap,
      roughness: 0.76,
      metalness: 0.05,
    })
  );
  const steelMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0x334155,
      map: metal.map,
      normalMap: metal.normalMap,
      roughness: 0.42,
      metalness: 0.78,
    })
  );
  const rackOrangeMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0xd97706,
      map: metal.map,
      normalMap: metal.normalMap,
      roughness: 0.44,
      metalness: 0.42,
    })
  );
  const rackSlateMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0x1e3a5f,
      map: metal.map,
      normalMap: metal.normalMap,
      roughness: 0.40,
      metalness: 0.62,
    })
  );
  const crateMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0xb78e5f,
      map: wood.map,
      normalMap: wood.normalMap,
      roughness: 0.84,
      metalness: 0.04,
    })
  );
  const cardboardMat = reg(new THREE.MeshStandardMaterial({ color: 0x8b6b4a, roughness: 0.88, metalness: 0.02 }));
  const strappingMat = reg(new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.42, metalness: 0.72 }));
  const wallMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0x3b4454,
      map: concrete.map,
      roughness: 0.85,
      metalness: 0.18,
    })
  );
  const safetyStripeMat = reg(new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.52 }));
  const ledFixtureMat = reg(
    new THREE.MeshStandardMaterial({ color: 0xf8fafc, emissive: 0xe2e8f0, emissiveIntensity: 1.45 })
  );

  // Concrete floor slab + yellow safety aisle edges
  const floor = new THREE.Mesh(reg(new THREE.BoxGeometry(30, 0.05, 26)), floorMat);
  floor.position.y = -0.025;
  floor.receiveShadow = true;
  root.add(floor);

  for (const sz of [-1.25, 1.25]) {
    const stripe = new THREE.Mesh(reg(new THREE.PlaneGeometry(16, 0.06)), safetyStripeMat);
    stripe.rotation.x = -Math.PI / 2;
    stripe.position.set(1.5, 0.002, sz);
    root.add(stripe);
  }

  // Enclosure outer warehouse walls + sectional loading-bay doors + structural I-beam columns & roof trusses
  const wallH = 6.8;
  for (const [wx, wz, sx, sz] of [
    [0, -12.5, 30, 0.3],
    [0, 12.5, 30, 0.3],
    [-14.5, 0, 0.3, 25],
    [14.5, 0, 0.3, 25],
  ] as const) {
    const wall = new THREE.Mesh(reg(new THREE.BoxGeometry(sx, wallH, sz)), wallMat);
    wall.position.set(wx, wallH / 2, wz);
    wall.receiveShadow = true;
    root.add(wall);
  }
  // Ribbed loading-bay doors on far aisle walls for specular depth
  const bayDoorGeo = reg(new THREE.BoxGeometry(0.08, 3.8, 3.2));
  const bayFrameGeo = reg(new THREE.BoxGeometry(0.14, 4.0, 3.45));
  for (const bz of [-5.5, 5.5]) {
    const frame = new THREE.Mesh(bayFrameGeo, rackOrangeMat);
    frame.position.set(14.32, 2.0, bz);
    root.add(frame);
    const door = new THREE.Mesh(bayDoorGeo, steelMat);
    door.position.set(14.28, 1.9, bz);
    root.add(door);
  }

  const ceiling = new THREE.Mesh(reg(new THREE.PlaneGeometry(30, 26)), wallMat);
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.y = wallH;
  root.add(ceiling);

  // Instanced structural columns & overhead roof trusses
  const colGeo = reg(new THREE.BoxGeometry(0.24, wallH, 0.24));
  const colCoords: [number, number][] = [];
  for (let x = -10; x <= 10; x += 5) {
    colCoords.push([x, -11.5], [x, 11.5]);
    const truss = new THREE.Mesh(reg(new THREE.BoxGeometry(0.22, 0.35, 23)), steelMat);
    truss.position.set(x, wallH - 0.35, 0);
    root.add(truss);
  }
  const cols = new THREE.InstancedMesh(colGeo, steelMat, colCoords.length);
  const d = new THREE.Object3D();
  colCoords.forEach(([x, z], i) => {
    d.position.set(x, wallH / 2, z);
    d.updateMatrix();
    cols.setMatrixAt(i, d.matrix);
  });
  root.add(cols);

  // Heavy industrial pallet racking bays flanking central navigation corridor (safely beyond y = +/-2.8m)
  const buildRackBay = (x: number, z: number) => {
    const rack = new THREE.Group();
    rack.position.set(x, 0, z);
    for (const px of [-1.2, 1.2]) {
      for (const pz of [-0.55, 0.55]) {
        const upright = new THREE.Mesh(reg(new THREE.BoxGeometry(0.08, 4.2, 0.08)), rackSlateMat);
        upright.position.set(px, 2.1, pz);
        upright.castShadow = true;
        rack.add(upright);
        // Yellow steel floor footguard bolted around rack bases
        const footGuard = new THREE.Mesh(reg(new THREE.BoxGeometry(0.14, 0.28, 0.14)), safetyStripeMat);
        footGuard.position.set(px, 0.14, pz);
        rack.add(footGuard);
      }
    }
    for (const beamY of [0.15, 1.55, 2.95]) {
      for (const pz of [-0.55, 0.55]) {
        const beam = new THREE.Mesh(reg(new THREE.BoxGeometry(2.45, 0.1, 0.06)), rackOrangeMat);
        beam.position.set(0, beamY, pz);
        beam.castShadow = true;
        rack.add(beam);
      }
      // Realistic open-runner wooden pallets + strapped cargo crates
      for (const ox of [-0.62, 0.62]) {
        const palletDeck = new THREE.Mesh(reg(new THREE.BoxGeometry(1.04, 0.035, 1.04)), crateMat);
        palletDeck.position.set(ox, beamY + 0.11, 0);
        palletDeck.castShadow = true;
        rack.add(palletDeck);
        for (const sx of [-0.42, 0.0, 0.42]) {
          const runner = new THREE.Mesh(reg(new THREE.BoxGeometry(0.10, 0.075, 1.02)), crateMat);
          runner.position.set(ox + sx, beamY + 0.055, 0);
          rack.add(runner);
        }

        const useCardboard = (beamY > 2.0) !== (ox > 0);
        const box = new THREE.Mesh(
          reg(new THREE.BoxGeometry(0.86, 0.82, 0.86)),
          useCardboard ? cardboardMat : crateMat
        );
        box.position.set(ox, beamY + 0.54, 0);
        box.castShadow = true;
        box.receiveShadow = true;
        rack.add(box);

        // Dark cargo strapping bands & recessed corner cap
        for (const strapX of [-0.24, 0.24]) {
          const strap = new THREE.Mesh(reg(new THREE.BoxGeometry(0.024, 0.84, 0.88)), strappingMat);
          strap.position.set(ox + strapX, beamY + 0.54, 0);
          rack.add(strap);
        }
      }
    }
    root.add(rack);
  };

  for (const rx of [-2.4, 1.2, 4.8]) {
    buildRackBay(rx, -3.4);
    buildRackBay(rx, 3.4);
  }

  // High-bay industrial LED fixtures + PointLights
  const highBays: THREE.PointLight[] = [];
  for (const [hx, hz] of [[-2.0, -1.8], [2.5, 1.8], [2.5, -1.8], [-2.0, 1.8]]) {
    const pendant = new THREE.Mesh(reg(new THREE.CylinderGeometry(0.28, 0.34, 0.12, 16)), ledFixtureMat);
    pendant.position.set(hx, wallH - 0.65, hz);
    root.add(pendant);
    const lgt = new THREE.PointLight(0xeef6ff, 9.0, 16, 1.5);
    lgt.position.set(hx, wallH - 0.9, hz);
    root.add(lgt);
    highBays.push(lgt);
  }

  return {
    root,
    update(_timeSec: number, nightMode: boolean, wetPavement: boolean): void {
      floorMat.roughness = wetPavement ? 0.25 : 0.76;
      floorMat.envMapIntensity = wetPavement ? 1.65 : 0.95;
      for (const l of highBays) l.intensity = nightMode ? 4.2 : 10.5;
    },
    dispose(): void {
      for (const item of disposables) item.dispose();
    },
  };
}
