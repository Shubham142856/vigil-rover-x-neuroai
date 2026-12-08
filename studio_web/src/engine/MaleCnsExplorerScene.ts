import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export type MaleCnsVariantKey = "mode3" | "relay_restored_3147" | "mode2";

export interface MaleCnsGraphBundle {
  source: string;
  full_traced_summary: {
    total_traced_neurons: number;
    directed_edges_min1: number;
    e6_findings: {
      variant_path_gain_ratio_t4t5: number;
      variant_path_gain_ratio_lc4: number;
      preregistered_gate: string;
      directional_readability_variant: number;
      directional_readability_mode3: number;
      disclaimer: string;
    };
  };
  group_meta: Record<string, { label: string; color: string }>;
  variants: Record<
    MaleCnsVariantKey,
    {
      name: string;
      n_nodes: number;
      n_edges: number;
      min_syn: number;
      group_counts: Record<string, number>;
      nodes: { id: number; g: string; p: [number, number, number] }[];
      edges_sampled: [number, number, number, number][]; // u, v, sign, weight
      edges_sampled_note: string;
    }
  >;
}

/**
 * Interactive GPU-buffered MaleCNS 3D Connectome Explorer using Instanced/Buffer Points and LineSegments.
 * Handles up to 5,177 nodes and 4,000 LOD top-synapse edges cleanly at 60+ FPS with population highlighting.
 */
export class MaleCnsExplorerScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly container: HTMLElement;

  private pointsObj: THREE.Points | null = null;
  private edgesObj: THREE.LineSegments | null = null;
  private bundle: MaleCnsGraphBundle | null = null;
  private rafId = 0;
  private resizeObserver: ResizeObserver;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.setSize(Math.max(320, container.clientWidth), Math.max(240, container.clientHeight));
    this.renderer.setClearColor(0x070b12, 1);
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(
      45,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.1,
      100
    );
    this.camera.position.set(0.4, 3.2, 11.2);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    this.resizeObserver = new ResizeObserver(() => {
      const w = Math.max(320, this.container.clientWidth);
      const h = Math.max(240, this.container.clientHeight);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    });
    this.resizeObserver.observe(container);

    const loop = () => {
      this.rafId = requestAnimationFrame(loop);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  async loadBundle(): Promise<MaleCnsGraphBundle> {
    if (this.bundle) return this.bundle;
    const res = await fetch("/assets/data/malecns_graphs.json");
    this.bundle = (await res.json()) as MaleCnsGraphBundle;
    return this.bundle;
  }

  renderVariant(variantKey: MaleCnsVariantKey, highlightGroup: string | "all"): void {
    if (!this.bundle) return;
    if (this.pointsObj) {
      this.scene.remove(this.pointsObj);
      this.pointsObj.geometry.dispose();
      (this.pointsObj.material as THREE.Material).dispose();
    }
    if (this.edgesObj) {
      this.scene.remove(this.edgesObj);
      this.edgesObj.geometry.dispose();
      (this.edgesObj.material as THREE.Material).dispose();
    }

    const v = this.bundle.variants[variantKey];
    const n = v.nodes.length;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const tmpCol = new THREE.Color();

    for (let i = 0; i < n; i++) {
      const node = v.nodes[i];
      pos[i * 3] = node.p[0];
      pos[i * 3 + 1] = node.p[1];
      pos[i * 3 + 2] = node.p[2];
      const hex = this.bundle.group_meta[node.g]?.color ?? "#64748b";
      tmpCol.set(hex);
      const dim = highlightGroup !== "all" && node.g !== highlightGroup ? 0.14 : 1.0;
      col[i * 3] = tmpCol.r * dim;
      col[i * 3 + 1] = tmpCol.g * dim;
      col[i * 3 + 2] = tmpCol.b * dim;
    }

    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    pGeo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const pMat = new THREE.PointsMaterial({ size: 0.11, vertexColors: true, transparent: true, opacity: 0.94 });
    this.pointsObj = new THREE.Points(pGeo, pMat);
    this.scene.add(this.pointsObj);

    // Sampled directed edges buffer (bright teal/cyan for excitatory relay pathways, subtle amber/crimson for inhibitory)
    const eCount = v.edges_sampled.length;
    const ePos = new Float32Array(eCount * 6);
    const eCol = new Float32Array(eCount * 6);
    for (let i = 0; i < eCount; i++) {
      const [u, dst, sign] = v.edges_sampled[i];
      const nu = v.nodes[u];
      const nv = v.nodes[dst];
      if (!nu || !nv) continue;
      ePos[i * 6] = nu.p[0];
      ePos[i * 6 + 1] = nu.p[1];
      ePos[i * 6 + 2] = nu.p[2];
      ePos[i * 6 + 3] = nv.p[0];
      ePos[i * 6 + 4] = nv.p[1];
      ePos[i * 6 + 5] = nv.p[2];

      const matchesGroup = highlightGroup === "all" || nu.g === highlightGroup || nv.g === highlightGroup;
      const intensity = matchesGroup ? (highlightGroup === "all" ? 0.34 : 0.85) : 0.04;
      const c = sign > 0 ? new THREE.Color(0x2dd4bf) : new THREE.Color(0xf43f5e);
      for (let k = 0; k < 2; k++) {
        eCol[i * 6 + k * 3] = c.r * intensity;
        eCol[i * 6 + k * 3 + 1] = c.g * intensity;
        eCol[i * 6 + k * 3 + 2] = c.b * intensity;
      }
    }

    const eGeo = new THREE.BufferGeometry();
    eGeo.setAttribute("position", new THREE.BufferAttribute(ePos, 3));
    eGeo.setAttribute("color", new THREE.BufferAttribute(eCol, 3));
    const eMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: highlightGroup === "all" ? 0.35 : 0.65,
      blending: THREE.AdditiveBlending,
    });
    this.edgesObj = new THREE.LineSegments(eGeo, eMat);
    this.scene.add(this.edgesObj);
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    if (this.pointsObj) {
      this.pointsObj.geometry.dispose();
      (this.pointsObj.material as THREE.Material).dispose();
    }
    if (this.edgesObj) {
      this.edgesObj.geometry.dispose();
      (this.edgesObj.material as THREE.Material).dispose();
    }
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
