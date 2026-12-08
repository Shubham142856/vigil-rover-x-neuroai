import * as THREE from "three";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import * as SkeletonUtils from "three/examples/jsm/utils/SkeletonUtils.js";

export type HdriKey =
  | "belfast_sunset_puresky_2k"
  | "urban_courtyard_1k"
  | "courtyard_night_1k"
  | "empty_warehouse_01_1k";

export type TextureSlug =
  | "concrete_tiles"
  | "concrete_tile_facade"
  | "asphalt_02"
  | "brick_pavement_02"
  | "concrete_floor_02"
  | "grass_path_3"
  | "metal_plate"
  | "wood_planks";

export interface PbrTextureSet {
  map: THREE.Texture;
  normalMap: THREE.Texture;
  roughnessMap: THREE.Texture;
}

/**
 * Manages cached Poly Haven CC0 HDRI environments, 1K PBR texture sets, 3D GLTF models,
 * and rigged GLB human characters with clean cloning and deterministic GPU resource disposal.
 */
export class AssetLibrary {
  private readonly textures = new Map<string, PbrTextureSet>();
  private readonly hdris = new Map<HdriKey, THREE.Texture>();
  private readonly gltfs = new Map<string, GLTF>();
  private readonly texLoader = new THREE.TextureLoader();
  private readonly rgbeLoader = new RGBELoader();
  private readonly gltfLoader = new GLTFLoader();
  private readonly maxAnisotropy: number;

  constructor(renderer: THREE.WebGLRenderer) {
    this.maxAnisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  }

  async loadHdri(key: HdriKey, pmrem: THREE.PMREMGenerator): Promise<THREE.Texture> {
    const cached = this.hdris.get(key);
    if (cached) return cached;

    const url = `/assets/hdri/${key}.hdr`;
    const equirect = await this.rgbeLoader.loadAsync(url);
    equirect.mapping = THREE.EquirectangularReflectionMapping;
    const envTex = pmrem.fromEquirectangular(equirect).texture;
    equirect.dispose();
    this.hdris.set(key, envTex);
    return envTex;
  }

  async loadPbrSet(slug: TextureSlug, repeatX = 1, repeatY = 1): Promise<PbrTextureSet> {
    const cacheKey = `${slug}:${repeatX}x${repeatY}`;
    const existing = this.textures.get(cacheKey);
    if (existing) return existing;

    const base = `/assets/textures/${slug}`;
    const [map, normalMap, roughnessMap] = await Promise.all([
      this.texLoader.loadAsync(`${base}/diffuse.jpg`),
      this.texLoader.loadAsync(`${base}/normal.jpg`),
      this.texLoader.loadAsync(`${base}/roughness.jpg`),
    ]);

    map.colorSpace = THREE.SRGBColorSpace;
    normalMap.colorSpace = THREE.NoColorSpace;
    roughnessMap.colorSpace = THREE.NoColorSpace;

    for (const tex of [map, normalMap, roughnessMap]) {
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(repeatX, repeatY);
      tex.anisotropy = this.maxAnisotropy;
      tex.needsUpdate = true;
    }

    const bundle = { map, normalMap, roughnessMap };
    this.textures.set(cacheKey, bundle);
    return bundle;
  }

  async loadGltf(url: string): Promise<GLTF> {
    const existing = this.gltfs.get(url);
    if (existing) return existing;
    const gltf = await this.gltfLoader.loadAsync(url);
    gltf.scene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
      }
    });
    this.gltfs.set(url, gltf);
    return gltf;
  }

  async instantiateModel(slug: string): Promise<THREE.Object3D> {
    const gltf = await this.loadGltf(`/assets/models/${slug}/${slug}_1k.gltf`);
    return gltf.scene.clone(true);
  }

  async instantiateCharacter(filename: string): Promise<{ root: THREE.Object3D; clips: THREE.AnimationClip[] }> {
    const gltf = await this.loadGltf(`/assets/characters/${filename}`);
    // SkeletonUtils.clone preserves skinned bone bindings across multiple concurrent pedestrians
    const cloned = SkeletonUtils.clone(gltf.scene);
    cloned.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = obj as THREE.Mesh;
        m.castShadow = true;
        m.receiveShadow = true;
      }
    });
    return { root: cloned, clips: gltf.animations };
  }

  /**
   * Procedural wet-puddle roughness modulation mask so plaza concrete tiles reflect HDRI sky & buildings
   * selectively in organic shallow puddles rather than looking uniformly plastic.
   */
  createPuddleMaskTexture(): THREE.CanvasTexture {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext("2d")!;
    // Base dry-ish slate roughness (bright = rough ~0.82)
    ctx.fillStyle = "rgb(208, 208, 208)";
    ctx.fillRect(0, 0, 512, 512);

    // Organic dark glossy rainwater puddles across walkway
    const puddles = [
      [140, 180, 95, 62, 0.3],
      [350, 290, 120, 72, -0.25],
      [230, 410, 88, 52, 0.15],
      [400, 115, 70, 45, 0.6],
      [95, 360, 65, 42, -0.4],
    ];
    for (const [cx, cy, rx, ry, rot] of puddles) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rot);
      ctx.scale(1, ry / rx);
      const grad = ctx.createRadialGradient(0, 0, rx * 0.12, 0, 0, rx);
      grad.addColorStop(0, "rgba(18, 18, 18, 0.96)");
      grad.addColorStop(0.65, "rgba(38, 38, 38, 0.85)");
      grad.addColorStop(1, "rgba(208, 208, 208, 0.0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(0, 0, rx, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.NoColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(3, 3);
    tex.anisotropy = this.maxAnisotropy;
    return tex;
  }

  createVigilPoleBannerTexture(): THREE.CanvasTexture {
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 512;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#0b192c";
    ctx.fillRect(0, 0, 256, 512);
    ctx.strokeStyle = "#14b8a6";
    ctx.lineWidth = 8;
    ctx.strokeRect(12, 12, 232, 488);

    // Stylized geometric wing emblem + VIGIL text matching reference campus banner
    ctx.fillStyle = "#e2e8f0";
    ctx.beginPath();
    ctx.moveTo(128, 175);
    ctx.lineTo(74, 95);
    ctx.lineTo(108, 125);
    ctx.lineTo(128, 150);
    ctx.lineTo(148, 125);
    ctx.lineTo(182, 95);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#f8fafc";
    ctx.font = "800 54px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("VIGIL", 128, 265);

    ctx.fillStyle = "#2dd4bf";
    ctx.font = "600 20px Consolas, monospace";
    ctx.fillText("ROVER X LABS", 128, 315);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = this.maxAnisotropy;
    return tex;
  }

  createRoadCrosswalkTexture(): THREE.CanvasTexture {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext("2d")!;
    ctx.clearRect(0, 0, 512, 512);
    ctx.fillStyle = "rgba(235, 238, 240, 0.85)";
    for (let i = 0; i < 6; i++) {
      ctx.fillRect(90, 38 + i * 76, 332, 42);
    }
    ctx.fillStyle = "rgba(240, 242, 245, 0.7)";
    ctx.fillRect(36, 16, 14, 480);
    ctx.fillRect(462, 16, 14, 480);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = this.maxAnisotropy;
    return tex;
  }

  createRoverBadgeTexture(): THREE.CanvasTexture {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 192;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#12171e";
    ctx.fillRect(0, 0, 512, 192);
    ctx.strokeStyle = "#1f2937";
    ctx.lineWidth = 6;
    ctx.strokeRect(8, 8, 496, 176);
    ctx.fillStyle = "#14b8a6";
    ctx.fillRect(28, 36, 14, 120);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "800 62px Inter, Segoe UI, system-ui, sans-serif";
    ctx.fillText("VIGIL X", 62, 102);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 21px Consolas, monospace";
    ctx.fillText("AUTONOMOUS NEURAL UGV", 64, 144);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = this.maxAnisotropy;
    return tex;
  }

  dispose(): void {
    for (const set of this.textures.values()) {
      set.map.dispose();
      set.normalMap.dispose();
      set.roughnessMap.dispose();
    }
    this.textures.clear();
    for (const h of this.hdris.values()) {
      h.dispose();
    }
    this.hdris.clear();
    this.gltfs.clear();
  }
}
