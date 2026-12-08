import * as THREE from "three";
import type { AssetLibrary } from "../assets";

export interface BuiltEnvironment {
  root: THREE.Group;
  update: (timeSec: number, nightMode: boolean, wetPavement: boolean) => void;
  dispose: () => void;
}

/**
 * Rebuilds the primary Urban University Campus matching the golden-hour boulevard composition:
 *   - Rectangular concrete/stone plaza tiles with real-time planar puddle reflections (Reflector) & wet roughness modulation
 *   - Multi-story modern glass curtain-wall atrium right along the left promenade with warm interior illumination
 *   - Loaded CC0 Poly Haven 3D models: painted_wooden_bench, modular_street_seating, street_lamp_01 (+ VIGIL banners),
 *     planter_box_01/02, periwinkle_plant / nettle_plant flowering beds, and scattered dry_quiver_leaf autumn leaves
 *   - Distant skyline towers silhouetted against golden-hour sunset/daylight HDRI haze
 *   - Strictly keeps decorative props outside the active 8x8 m navigation zone so PyBullet geometry stays 100% honest.
 */
export async function buildUrbanCampusEnvironment(assets: AssetLibrary): Promise<BuiltEnvironment> {
  const root = new THREE.Group();
  root.name = "urban_campus_environment";

  const [tiles, facadeTex, asphalt, brick, grass, concrete] = await Promise.all([
    assets.loadPbrSet("concrete_tiles", 14, 14),
    assets.loadPbrSet("concrete_tile_facade", 6, 3),
    assets.loadPbrSet("asphalt_02", 14, 4),
    assets.loadPbrSet("brick_pavement_02", 8, 4),
    assets.loadPbrSet("grass_path_3", 8, 8),
    assets.loadPbrSet("concrete_floor_02", 8, 8),
  ]);

  const puddleMask = assets.createPuddleMaskTexture();
  const crosswalkTex = assets.createRoadCrosswalkTexture();
  const bannerTex = assets.createVigilPoleBannerTexture();

  const disposables: { dispose(): void }[] = [puddleMask, crosswalkTex, bannerTex];
  const reg = <T extends { dispose(): void }>(x: T): T => {
    disposables.push(x);
    return x;
  };

  // Opaque ground-anchored stone plaza floor (uses puddle roughness & clearcoat sheen without transparent holes into sky)
  const tileMat = reg(
    new THREE.MeshPhysicalMaterial({
      color: 0xd9dde2,
      map: tiles.map,
      normalMap: tiles.normalMap,
      roughnessMap: puddleMask,
      clearcoatRoughnessMap: puddleMask,
      roughness: 0.72,
      metalness: 0.04,
      clearcoat: 0.85,
      clearcoatRoughness: 0.08,
      envMapIntensity: 1.9,
      transparent: false,
      opacity: 1.0,
    })
  );

  const plazaSlab = new THREE.Mesh(reg(new THREE.BoxGeometry(38, 0.06, 36)), tileMat);
  plazaSlab.position.set(5.0, -0.03, 0);
  plazaSlab.receiveShadow = true;
  root.add(plazaSlab);

  // Seamless wide horizon ground extending past camera far fog so campus never looks like a floating slab
  const lawnMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0x567343,
      map: grass.map,
      normalMap: grass.normalMap,
      roughnessMap: grass.roughnessMap,
      roughness: 0.94,
    })
  );
  const outerLawn = new THREE.Mesh(reg(new THREE.PlaneGeometry(600, 600)), lawnMat);
  outerLawn.rotation.x = -Math.PI / 2;
  outerLawn.position.y = -0.015;
  outerLawn.receiveShadow = true;
  root.add(outerLawn);

  // Roadway cross-lane further down the boulevard (x = 4.5..7.5 m) so main crossing arena sits on wide promenade
  const asphaltMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: asphalt.map,
      normalMap: asphalt.normalMap,
      roughnessMap: asphalt.roughnessMap,
      roughness: 0.72,
      metalness: 0.05,
    })
  );
  const crossRoad = new THREE.Mesh(reg(new THREE.BoxGeometry(3.6, 0.012, 34)), asphaltMat);
  crossRoad.position.set(5.4, -0.004, 0);
  crossRoad.receiveShadow = true;
  root.add(crossRoad);

  const crosswalk = new THREE.Mesh(
    reg(new THREE.PlaneGeometry(1.7, 3.0)),
    reg(new THREE.MeshStandardMaterial({ map: crosswalkTex, transparent: true, roughness: 0.7, depthWrite: false }))
  );
  crosswalk.rotation.x = -Math.PI / 2;
  crosswalk.position.set(5.4, 0.003, 0);
  root.add(crosswalk);

  // Architectural Materials
  const facadeMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0xc8cdd2,
      map: facadeTex.map,
      normalMap: facadeTex.normalMap,
      roughnessMap: facadeTex.roughnessMap,
      roughness: 0.76,
    })
  );
  const brickWallMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0xa26658,
      map: brick.map,
      normalMap: brick.normalMap,
      roughnessMap: brick.roughnessMap,
      roughness: 0.85,
    })
  );
  const darkMullionMat = reg(new THREE.MeshStandardMaterial({ color: 0x161c24, metalness: 0.84, roughness: 0.3 }));
  const glassFacadeMat = reg(
    new THREE.MeshPhysicalMaterial({
      color: 0x7da4bc,
      metalness: 0.15,
      roughness: 0.06,
      transmission: 0.36,
      ior: 1.5,
      reflectivity: 0.94,
      envMapIntensity: 1.85,
      transparent: true,
      opacity: 0.86,
    })
  );
  const warmInteriorMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0x26211c,
      emissive: 0xffb86c,
      emissiveIntensity: 0.55,
      roughness: 0.88,
    })
  );
  const concreteTrimMat = reg(
    new THREE.MeshStandardMaterial({
      color: 0xcbd0d6,
      map: concrete.map,
      normalMap: concrete.normalMap,
      roughness: 0.78,
    })
  );

  // --- Modern University Glass Curtain-Wall Atrium (Left & Right Boulevard Buildings) ---
  const buildGlassCampusHall = (
    name: string,
    cx: number,
    cz: number,
    lenX: number,
    depZ: number,
    floors: number
  ) => {
    const g = new THREE.Group();
    g.name = name;
    g.position.set(cx, 0, cz);
    const flH = 3.4;
    const totalH = floors * flH;

    // Warm glowing interior core grounded flush on y = 0
    const core = new THREE.Mesh(reg(new THREE.BoxGeometry(lenX - 0.7, totalH, depZ - 0.8)), warmInteriorMat);
    core.position.y = totalH / 2;
    g.add(core);

    // Interior concrete floor plates + solid ground plinth
    for (let fl = 0; fl <= floors; fl++) {
      const slab = new THREE.Mesh(reg(new THREE.BoxGeometry(lenX + 0.16, 0.32, depZ + 0.18)), facadeMat);
      slab.position.y = fl * flH + 0.16;
      slab.castShadow = true;
      slab.receiveShadow = true;
      g.add(slab);
    }

    // Brick structural anchor end-core flush on y = 0
    const brickTower = new THREE.Mesh(reg(new THREE.BoxGeometry(lenX * 0.22, totalH + 0.8, depZ + 0.25)), brickWallMat);
    brickTower.position.set(-lenX * 0.39, (totalH + 0.8) / 2, 0);
    brickTower.castShadow = true;
    brickTower.receiveShadow = true;
    g.add(brickTower);

    // Glass facade skin seated directly onto ground plinth (y = 0)
    const glassSkin = new THREE.Mesh(reg(new THREE.BoxGeometry(lenX * 0.78, totalH, depZ)), glassFacadeMat);
    glassSkin.position.set(lenX * 0.11, totalH / 2, 0);
    g.add(glassSkin);

    // Structural window mullions grounded directly on y = 0
    const nBays = Math.floor((lenX * 0.78) / 1.9);
    const mullionGeo = reg(new THREE.BoxGeometry(0.11, totalH, 0.18));
    const startX = lenX * 0.11 - (lenX * 0.78) / 2;
    for (let i = 0; i <= nBays; i++) {
      const mx = startX + (i / nBays) * (lenX * 0.78);
      for (const sideZ of [-depZ / 2, depZ / 2]) {
        const mullion = new THREE.Mesh(mullionGeo, darkMullionMat);
        mullion.position.set(mx, totalH / 2, sideZ);
        mullion.castShadow = true;
        g.add(mullion);
      }
    }

    // Horizontal aluminum floor spandrel transoms & brushed coping along curtain wall
    const transomGeo = reg(new THREE.BoxGeometry(lenX * 0.78, 0.09, depZ + 0.14));
    for (let fl = 1; fl <= floors; fl++) {
      const transom = new THREE.Mesh(transomGeo, darkMullionMat);
      transom.position.set(lenX * 0.11, fl * flH - 0.06, 0);
      g.add(transom);
    }

    // Overhanging facade entrance marquee facing boulevard
    const sideDir = cz < 0 ? 1 : -1;
    const marquee = new THREE.Mesh(reg(new THREE.BoxGeometry(6.4, 0.16, 1.9)), darkMullionMat);
    marquee.position.set(lenX * 0.12, 3.4, sideDir * (depZ / 2 + 0.9));
    marquee.castShadow = true;
    g.add(marquee);

    root.add(g);
  };

  // Raised granite sidewalk curbstones framing the main promenade cleanly outside navigation lane (z = +/-2.2m)
  const curbGeo = reg(new THREE.BoxGeometry(28, 0.09, 0.18));
  for (const cz of [-2.22, 2.22]) {
    const curb = new THREE.Mesh(curbGeo, concreteTrimMat);
    curb.position.set(5.5, 0.045, cz);
    curb.receiveShadow = true;
    curb.castShadow = true;
    root.add(curb);
  }

  // Left glass pavilion right alongside promenade (matching Image 2 left-side sunlit glass building!)
  buildGlassCampusHall("left_robotics_atrium", 8.0, -7.8, 22.0, 7.6, 3);
  // Right academic brick & glass terrace facing across the promenade
  buildGlassCampusHall("right_neuro_hall", 11.5, 9.8, 20.0, 7.4, 3);

  // Distant atmospheric skyline buildings down the boulevard (+X horizon)
  const skylineMat = reg(new THREE.MeshStandardMaterial({ color: 0x7c8a98, roughness: 0.75, metalness: 0.18 }));
  for (const [sx, sz, sw, sh, sd] of [
    [29, -9.5, 8, 17, 8],
    [34, 8.5, 9, 22, 9],
    [40, -1.5, 11, 27, 10],
    [32, -21, 10, 15, 9],
  ] as const) {
    const tower = new THREE.Mesh(reg(new THREE.BoxGeometry(sw, sh, sd)), skylineMat);
    tower.position.set(sx, sh / 2, sz);
    root.add(tower);
  }

  // --- Campus Promenade Trees (Lightweight Tapered Trunks + Warm Sunlit Canopy Clusters) ---
  const barkMat = reg(new THREE.MeshStandardMaterial({ color: 0x4c3a2c, roughness: 0.94 }));
  const warmLeafMat = reg(new THREE.MeshStandardMaterial({ color: 0x5c7f3e, roughness: 0.84 }));
  const sunlitGoldLeafMat = reg(new THREE.MeshStandardMaterial({ color: 0x9c8236, roughness: 0.84 }));
  const canopyGroups: THREE.Group[] = [];
  for (const [tx, tz, tint] of [
    [4.4, -2.9, 0],
    [9.8, -2.9, 1],
    [15.2, -2.9, 0],
    [6.6, 3.2, 1],
    [12.4, 3.2, 0],
    [-2.8, -3.5, 0],
  ] as const) {
    const trunk = new THREE.Mesh(reg(new THREE.CylinderGeometry(0.11, 0.17, 2.35, 10)), barkMat);
    trunk.position.set(tx, 1.175, tz);
    trunk.castShadow = true;
    root.add(trunk);

    const canopy = new THREE.Group();
    canopy.position.set(tx, 2.75, tz);
    for (const [ox, oy, oz, rad] of [
      [0, 0.45, 0, 1.12],
      [0.72, -0.05, 0.35, 0.85],
      [-0.65, 0.08, -0.45, 0.88],
      [0.2, 0.98, -0.22, 0.78],
      [-0.25, 0.6, 0.55, 0.72],
    ]) {
      const m = new THREE.Mesh(
        reg(new THREE.IcosahedronGeometry(rad, 1)),
        tint === 1 ? sunlitGoldLeafMat : warmLeafMat
      );
      m.position.set(ox, oy, oz);
      m.castShadow = true;
      m.receiveShadow = true;
      canopy.add(m);
    }
    root.add(canopy);
    canopyGroups.push(canopy);
  }

  // --- Raised Granite Planters along Walkways (dark soil + dense botanical clusters + Poly Haven GLTFs) ---
  const soilMat = reg(new THREE.MeshStandardMaterial({ color: 0x261d17, roughness: 0.96, metalness: 0.0 }));
  const shrubDarkMat = reg(new THREE.MeshStandardMaterial({ color: 0x2f5a2b, roughness: 0.85 }));
  const shrubLightMat = reg(new THREE.MeshStandardMaterial({ color: 0x4c7c38, roughness: 0.82 }));
  const planterSpecs: [number, number][] = [
    [2.6, -2.85],
    [7.4, -2.85],
    [3.8, 2.95],
    [9.2, 2.95],
  ];
  for (const [px, pz] of planterSpecs) {
    // Chamfered architectural stone plinth + coping lip
    const box = new THREE.Mesh(reg(new THREE.BoxGeometry(1.18, 0.38, 1.18)), concreteTrimMat);
    box.position.set(px, 0.19, pz);
    box.castShadow = true;
    box.receiveShadow = true;
    root.add(box);
    const coping = new THREE.Mesh(reg(new THREE.BoxGeometry(1.26, 0.06, 1.26)), concreteTrimMat);
    coping.position.set(px, 0.40, pz);
    coping.castShadow = true;
    coping.receiveShadow = true;
    root.add(coping);
    const soil = new THREE.Mesh(reg(new THREE.BoxGeometry(1.06, 0.04, 1.06)), soilMat);
    soil.position.set(px, 0.415, pz);
    soil.receiveShadow = true;
    root.add(soil);

    // Natural multi-layered green foliage clusters replacing flat geometric sphere placeholder
    const bushOffsets: [number, number, number, number][] = [
      [-0.18, 0.50, -0.14, 0.17],
      [0.16, 0.49, 0.14, 0.16],
      [-0.10, 0.52, 0.20, 0.15],
      [0.20, 0.50, -0.18, 0.14],
      [0.0, 0.55, 0.0, 0.19],
    ];
    for (let bi = 0; bi < bushOffsets.length; bi++) {
      const [ox, oy, oz, r] = bushOffsets[bi];
      const tuft = new THREE.Mesh(
        reg(new THREE.IcosahedronGeometry(r, 1)),
        bi % 2 === 0 ? shrubDarkMat : shrubLightMat
      );
      tuft.scale.set(1.15, 0.78, 1.1);
      tuft.position.set(px + ox, oy, pz + oz);
      tuft.castShadow = true;
      root.add(tuft);
    }
  }

  // --- Streetlights with VIGIL Navy Vertical Banners (matching Image 2 promenade!) ---
  const streetLights: THREE.PointLight[] = [];
  const bulbMat = reg(new THREE.MeshStandardMaterial({ color: 0xfef3c7, emissive: 0xfde68a, emissiveIntensity: 0.2 }));
  const bannerMat = reg(new THREE.MeshStandardMaterial({ map: bannerTex, roughness: 0.75, side: THREE.DoubleSide }));
  const lampPositions: [number, number][] = [
    [3.6, -2.55],
    [11.2, -2.55],
    [5.2, 2.65],
    [12.8, 2.65],
  ];
  for (const [lx, lz] of lampPositions) {
    const pole = new THREE.Mesh(reg(new THREE.CylinderGeometry(0.04, 0.065, 4.1, 10)), darkMullionMat);
    pole.position.set(lx, 2.05, lz);
    pole.castShadow = true;
    root.add(pole);

    // VIGIL navy vertical banner hanging from mast bracket
    const bannerArm = new THREE.Mesh(reg(new THREE.BoxGeometry(0.03, 0.03, 0.55)), darkMullionMat);
    bannerArm.position.set(lx, 2.95, lz + (lz < 0 ? 0.28 : -0.28));
    root.add(bannerArm);
    const banner = new THREE.Mesh(reg(new THREE.PlaneGeometry(0.46, 0.96)), bannerMat);
    banner.position.set(lx, 2.45, lz + (lz < 0 ? 0.34 : -0.34));
    banner.rotation.y = Math.PI / 2;
    banner.castShadow = true;
    root.add(banner);

    const head = new THREE.Mesh(reg(new THREE.BoxGeometry(0.28, 0.06, 0.16)), bulbMat);
    head.position.set(lx, 4.05, lz + (lz < 0 ? 0.25 : -0.25));
    root.add(head);

    const pt = new THREE.PointLight(0xffdfa8, 0, 14, 1.7);
    pt.position.set(lx, 3.85, lz + (lz < 0 ? 0.25 : -0.25));
    root.add(pt);
    streetLights.push(pt);
  }

  // Centers any loaded multi-submesh GLTF asset in XZ and seats its lowest vertex cleanly at targetY
  const centerAndGroundProp = (obj: THREE.Object3D, tx: number, ty: number, tz: number) => {
    obj.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(obj);
    if (!box.isEmpty()) {
      const cx = (box.min.x + box.max.x) * 0.5;
      const cz = (box.min.z + box.max.z) * 0.5;
      obj.position.x += tx - cx;
      obj.position.z += tz - cz;
      obj.position.y += ty - box.min.y;
    } else {
      obj.position.set(tx, ty, tz);
    }
  };

  // --- Asynchronous Upgrade with Verified CC0 Poly Haven 3D GLTF Models ---
  void (async () => {
    try {
      const benchPlaces: [number, number, number][] = [
        [1.1, -2.35, 0],
        [6.1, -2.35, 0],
        [7.2, 2.45, Math.PI],
      ];
      for (const [bx, bz, ry] of benchPlaces) {
        const bench = await assets.instantiateModel("painted_wooden_bench");
        bench.rotation.y = ry;
        centerAndGroundProp(bench, bx, 0.0, bz);
        root.add(bench);
      }

      // Flowering periwinkle & nettle shrubs centered & grounded cleanly inside granite planter soil bed
      for (const [px, pz] of planterSpecs) {
        const plant = await assets.instantiateModel("periwinkle_plant");
        plant.scale.setScalar(1.0);
        centerAndGroundProp(plant, px - 0.12, 0.43, pz);
        root.add(plant);
        const shrub = await assets.instantiateModel("nettle_plant");
        shrub.scale.setScalar(0.85);
        centerAndGroundProp(shrub, px + 0.16, 0.43, pz - 0.08);
        root.add(shrub);
      }
      // Keep the active navigation promenade spotless (no spiky dry_quiver_leaf claws across rover lane)
    } catch (err) {
      console.warn("Optional Poly Haven GLTF prop instantiation notice:", err);
    }
  })();

  let prevWetState: boolean | null = null;
  return {
    root,
    update(timeSec: number, nightMode: boolean, wetPavement: boolean): void {
      for (let i = 0; i < canopyGroups.length; i++) {
        canopyGroups[i].rotation.z = Math.sin(timeSec * 1.1 + i * 1.3) * 0.025;
      }

      if (prevWetState !== wetPavement) {
        prevWetState = wetPavement;
        // Modulate opaque wet-stone gloss & reflection sheen without transparent see-through floor glitches
        tileMat.color.setHex(wetPavement ? 0xa3adb8 : 0xd9dde2);
        tileMat.roughness = wetPavement ? 0.32 : 0.78;
        tileMat.clearcoat = wetPavement ? 0.92 : 0.12;
        tileMat.clearcoatRoughness = wetPavement ? 0.07 : 0.35;
        tileMat.envMapIntensity = wetPavement ? 2.15 : 1.05;
        tileMat.needsUpdate = true;
        asphaltMat.color.setHex(wetPavement ? 0xb4bdc8 : 0xffffff);
        asphaltMat.roughness = wetPavement ? 0.25 : 0.72;
      }

      const lux = nightMode ? 9.0 : 0.0;
      for (const l of streetLights) l.intensity = lux;
      bulbMat.emissiveIntensity = nightMode ? 2.4 : 0.2;
      warmInteriorMat.emissiveIntensity = nightMode ? 1.1 : 0.55;
    },
    dispose(): void {
      for (const d of disposables) d.dispose();
    },
  };
}
