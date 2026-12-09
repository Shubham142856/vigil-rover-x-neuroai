import * as THREE from 'three';

function makeCanvas(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

/**
 * Deterministic pseudo-random helper so procedural textures look sharp and consistent.
 */
function seededRand(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

export interface ProceduralTextureSet {
  terrainAlbedo: THREE.CanvasTexture;
  terrainBump: THREE.CanvasTexture;
  kaptonAlbedo: THREE.CanvasTexture;
  kaptonBump: THREE.CanvasTexture;
  solarPanelAlbedo: THREE.CanvasTexture;
  landingPadAlbedo: THREE.CanvasTexture;
  contactShadowAlpha: THREE.CanvasTexture;
  dispose: () => void;
}

export function createProceduralTextures(
  maxAnisotropy: number,
  terrainTintHex: string,
): ProceduralTextureSet {
  const aniso = Math.min(8, Math.max(1, maxAnisotropy));

  // 1. Martian Regolith Terrain Albedo + Bump
  const [tCanvas, tCtx] = makeCanvas(512, 512);
  const [tbCanvas, tbCtx] = makeCanvas(512, 512);
  const rand = seededRand(4219);

  tCtx.fillStyle = terrainTintHex;
  tCtx.fillRect(0, 0, 512, 512);
  tbCtx.fillStyle = '#808080';
  tbCtx.fillRect(0, 0, 512, 512);

  // Subtle wind-swept sand ripples
  for (let y = 0; y < 512; y += 3) {
    const wave = Math.sin((y / 512) * Math.PI * 24) * 0.5 + 0.5;
    tCtx.fillStyle = `rgba(40, 18, 12, ${0.03 + wave * 0.05})`;
    tCtx.fillRect(0, y, 512, 2);
    const bVal = Math.round(112 + wave * 34);
    tbCtx.fillStyle = `rgb(${bVal},${bVal},${bVal})`;
    tbCtx.fillRect(0, y, 512, 2);
  }

  // Fine mineral grain & regolith grit
  for (let i = 0; i < 6500; i++) {
    const x = rand() * 512;
    const y = rand() * 512;
    const r = 0.7 + rand() * 2.4;
    const bright = rand() > 0.5;
    tCtx.fillStyle = bright
      ? `rgba(245, 198, 160, ${0.06 + rand() * 0.09})`
      : `rgba(38, 18, 14, ${0.08 + rand() * 0.12})`;
    tCtx.beginPath();
    tCtx.arc(x, y, r, 0, Math.PI * 2);
    tCtx.fill();

    const bv = bright ? 165 : 85;
    tbCtx.fillStyle = `rgba(${bv},${bv},${bv},0.32)`;
    tbCtx.fillRect(x, y, r * 1.4, r * 1.4);
  }

  const terrainAlbedo = new THREE.CanvasTexture(tCanvas);
  terrainAlbedo.colorSpace = THREE.SRGBColorSpace;
  terrainAlbedo.wrapS = THREE.RepeatWrapping;
  terrainAlbedo.wrapT = THREE.RepeatWrapping;
  terrainAlbedo.repeat.set(22, 22);
  terrainAlbedo.anisotropy = aniso;

  const terrainBump = new THREE.CanvasTexture(tbCanvas);
  terrainBump.wrapS = THREE.RepeatWrapping;
  terrainBump.wrapT = THREE.RepeatWrapping;
  terrainBump.repeat.set(22, 22);
  terrainBump.anisotropy = aniso;

  // 2. Crinkled Gold Kapton Thermal Foil
  const [kCanvas, kCtx] = makeCanvas(256, 256);
  const [kbCanvas, kbCtx] = makeCanvas(256, 256);
  kCtx.fillStyle = '#d4a02c';
  kCtx.fillRect(0, 0, 256, 256);
  kbCtx.fillStyle = '#808080';
  kbCtx.fillRect(0, 0, 256, 256);

  const kRand = seededRand(9012);
  for (let i = 0; i < 420; i++) {
    const x = kRand() * 256;
    const y = kRand() * 256;
    const sz = 6 + kRand() * 18;
    const shade = kRand();
    kCtx.fillStyle =
      shade > 0.5
        ? `rgba(255, 226, 128, ${0.15 + shade * 0.16})`
        : `rgba(128, 82, 14, ${0.15 + (1 - shade) * 0.2})`;
    kCtx.beginPath();
    kCtx.moveTo(x, y);
    kCtx.lineTo(x + sz, y + (kRand() - 0.5) * sz);
    kCtx.lineTo(x + (kRand() - 0.5) * sz, y + sz);
    kCtx.closePath();
    kCtx.fill();

    const bv = Math.round(80 + shade * 110);
    kbCtx.fillStyle = `rgba(${bv},${bv},${bv},0.45)`;
    kbCtx.beginPath();
    kbCtx.moveTo(x, y);
    kbCtx.lineTo(x + sz, y + (kRand() - 0.5) * sz);
    kbCtx.lineTo(x + (kRand() - 0.5) * sz, y + sz);
    kbCtx.closePath();
    kbCtx.fill();
  }

  const kaptonAlbedo = new THREE.CanvasTexture(kCanvas);
  kaptonAlbedo.colorSpace = THREE.SRGBColorSpace;
  kaptonAlbedo.wrapS = THREE.RepeatWrapping;
  kaptonAlbedo.wrapT = THREE.RepeatWrapping;
  kaptonAlbedo.anisotropy = aniso;

  const kaptonBump = new THREE.CanvasTexture(kbCanvas);
  kaptonBump.wrapS = THREE.RepeatWrapping;
  kaptonBump.wrapT = THREE.RepeatWrapping;
  kaptonBump.anisotropy = aniso;

  // 3. Solar Photovoltaic Cell Grid
  const [sCanvas, sCtx] = makeCanvas(256, 256);
  sCtx.fillStyle = '#0f1c35';
  sCtx.fillRect(0, 0, 256, 256);

  // Subtle metallic silicon sheen gradient
  const sGrad = sCtx.createLinearGradient(0, 0, 256, 256);
  sGrad.addColorStop(0, 'rgba(38, 88, 165, 0.22)');
  sGrad.addColorStop(0.5, 'rgba(14, 30, 62, 0.05)');
  sGrad.addColorStop(1, 'rgba(56, 128, 210, 0.25)');
  sCtx.fillStyle = sGrad;
  sCtx.fillRect(0, 0, 256, 256);

  // Cell dividers
  sCtx.strokeStyle = 'rgba(176, 206, 238, 0.55)';
  sCtx.lineWidth = 2;
  for (let i = 0; i <= 256; i += 32) {
    sCtx.beginPath();
    sCtx.moveTo(i, 0);
    sCtx.lineTo(i, 256);
    sCtx.stroke();
    sCtx.beginPath();
    sCtx.moveTo(0, i);
    sCtx.lineTo(256, i);
    sCtx.stroke();
  }
  // Fine horizontal busbars
  sCtx.strokeStyle = 'rgba(140, 180, 225, 0.22)';
  sCtx.lineWidth = 1;
  for (let y = 8; y < 256; y += 8) {
    sCtx.beginPath();
    sCtx.moveTo(0, y);
    sCtx.lineTo(256, y);
    sCtx.stroke();
  }

  const solarPanelAlbedo = new THREE.CanvasTexture(sCanvas);
  solarPanelAlbedo.colorSpace = THREE.SRGBColorSpace;
  solarPanelAlbedo.anisotropy = aniso;

  // 4. Landing Pad Concrete + Hazard Markings
  const [pCanvas, pCtx] = makeCanvas(512, 512);
  pCtx.fillStyle = '#2c313a';
  pCtx.fillRect(0, 0, 512, 512);

  // Outer warning ring
  pCtx.strokeStyle = '#f59e0b';
  pCtx.lineWidth = 14;
  pCtx.setLineDash([28, 18]);
  pCtx.beginPath();
  pCtx.arc(256, 256, 212, 0, Math.PI * 2);
  pCtx.stroke();

  // Inner technical ring
  pCtx.setLineDash([]);
  pCtx.strokeStyle = 'rgba(226, 232, 240, 0.45)';
  pCtx.lineWidth = 4;
  pCtx.beginPath();
  pCtx.arc(256, 256, 152, 0, Math.PI * 2);
  pCtx.stroke();

  // Center H / Crosshair
  pCtx.strokeStyle = '#e2e8f0';
  pCtx.lineWidth = 12;
  pCtx.beginPath();
  pCtx.moveTo(212, 194);
  pCtx.lineTo(212, 318);
  pCtx.moveTo(300, 194);
  pCtx.lineTo(300, 318);
  pCtx.moveTo(212, 256);
  pCtx.lineTo(300, 256);
  pCtx.stroke();

  // Subtle surface scuffing
  const pRand = seededRand(7741);
  for (let i = 0; i < 800; i++) {
    pCtx.fillStyle = `rgba(15, 18, 24, ${pRand() * 0.14})`;
    pCtx.fillRect(pRand() * 512, pRand() * 512, 4, 4);
  }

  const landingPadAlbedo = new THREE.CanvasTexture(pCanvas);
  landingPadAlbedo.colorSpace = THREE.SRGBColorSpace;
  landingPadAlbedo.anisotropy = aniso;

  // 5. Soft Radial Contact Shadow Alpha Map
  const [cCanvas, cCtx] = makeCanvas(128, 128);
  const cGrad = cCtx.createRadialGradient(64, 64, 10, 64, 64, 62);
  cGrad.addColorStop(0, 'rgba(0, 0, 0, 0.85)');
  cGrad.addColorStop(0.55, 'rgba(0, 0, 0, 0.45)');
  cGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  cCtx.fillStyle = cGrad;
  cCtx.fillRect(0, 0, 128, 128);

  const contactShadowAlpha = new THREE.CanvasTexture(cCanvas);

  return {
    terrainAlbedo,
    terrainBump,
    kaptonAlbedo,
    kaptonBump,
    solarPanelAlbedo,
    landingPadAlbedo,
    contactShadowAlpha,
    dispose: () => {
      terrainAlbedo.dispose();
      terrainBump.dispose();
      kaptonAlbedo.dispose();
      kaptonBump.dispose();
      solarPanelAlbedo.dispose();
      landingPadAlbedo.dispose();
      contactShadowAlpha.dispose();
    },
  };
}
