import * as THREE from 'three';

function makeCanvas(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  return [canvas, ctx];
}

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

  // 1. Martian Regolith Wind-Rippled Sand & Basalt Pebble Albedo + Bump
  const [tCanvas, tCtx] = makeCanvas(512, 512);
  const [tbCanvas, tbCtx] = makeCanvas(512, 512);
  const rand = seededRand(4219);

  tCtx.fillStyle = terrainTintHex;
  tCtx.fillRect(0, 0, 512, 512);
  tbCtx.fillStyle = '#808080';
  tbCtx.fillRect(0, 0, 512, 512);

  // Wind-carved aeolian sand ripples
  for (let y = 0; y < 512; y += 6) {
    const wave = Math.sin((y / 512) * Math.PI * 16) * 0.5 + 0.5;
    tCtx.fillStyle =
      wave > 0.5
        ? `rgba(235, 168, 120, ${0.03 + wave * 0.05})`
        : `rgba(42, 18, 10, ${0.04 + (1 - wave) * 0.06})`;
    tCtx.fillRect(0, y, 512, 4);

    const bv = Math.round(112 + wave * 34);
    tbCtx.fillStyle = `rgb(${bv},${bv},${bv})`;
    tbCtx.fillRect(0, y, 512, 4);
  }

  // Fine mineral dust & dark basalt pebbles
  for (let i = 0; i < 9000; i++) {
    const x = rand() * 512;
    const y = rand() * 512;
    const r = 0.7 + rand() * 2.2;
    const bright = rand() > 0.52;
    tCtx.fillStyle = bright
      ? `rgba(225, 152, 102, ${0.05 + rand() * 0.09})`
      : `rgba(48, 24, 16, ${0.08 + rand() * 0.14})`;
    tCtx.fillRect(x, y, r, r);

    const bv = bright ? 168 : 88;
    tbCtx.fillStyle = `rgba(${bv},${bv},${bv},0.42)`;
    tbCtx.fillRect(x, y, r * 1.2, r * 1.2);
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

  // 2. Crinkled Gold Kapton MLI Thermal Foil (Rover Warm-Box)
  const [kCanvas, kCtx] = makeCanvas(256, 256);
  const [kbCanvas, kbCtx] = makeCanvas(256, 256);
  kCtx.fillStyle = '#c8962e';
  kCtx.fillRect(0, 0, 256, 256);
  kbCtx.fillStyle = '#808080';
  kbCtx.fillRect(0, 0, 256, 256);

  const kRand = seededRand(9012);
  for (let i = 0; i < 420; i++) {
    const x = kRand() * 256;
    const y = kRand() * 256;
    const s = 8 + kRand() * 22;
    const shade = kRand();
    kCtx.fillStyle =
      shade > 0.5
        ? `rgba(255, 226, 138, ${0.12 + shade * 0.14})`
        : `rgba(115, 72, 14, ${0.12 + (1 - shade) * 0.16})`;
    kCtx.beginPath();
    kCtx.moveTo(x, y);
    kCtx.lineTo(x + s, y + (kRand() - 0.5) * s);
    kCtx.lineTo(x + (kRand() - 0.5) * s, y + s);
    kCtx.closePath();
    kCtx.fill();

    const bv = Math.round(70 + shade * 120);
    kbCtx.fillStyle = `rgb(${bv},${bv},${bv})`;
    kbCtx.beginPath();
    kbCtx.moveTo(x, y);
    kbCtx.lineTo(x + s, y + (kRand() - 0.5) * s);
    kbCtx.lineTo(x + (kRand() - 0.5) * s, y + s);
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

  // 3. Solar Photovoltaic Array Cell Grid
  const [sCanvas, sCtx] = makeCanvas(256, 256);
  sCtx.fillStyle = '#0f1c38';
  sCtx.fillRect(0, 0, 256, 256);
  const sGrad = sCtx.createLinearGradient(0, 0, 256, 256);
  sGrad.addColorStop(0, 'rgba(38, 88, 165, 0.25)');
  sGrad.addColorStop(0.5, 'rgba(14, 30, 62, 0.05)');
  sGrad.addColorStop(1, 'rgba(56, 128, 210, 0.28)');
  sCtx.fillStyle = sGrad;
  sCtx.fillRect(0, 0, 256, 256);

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

  const solarPanelAlbedo = new THREE.CanvasTexture(sCanvas);
  solarPanelAlbedo.colorSpace = THREE.SRGBColorSpace;
  solarPanelAlbedo.anisotropy = aniso;

  // 4. Planetary Rover Landing Pad (PAD 01)
  const [pCanvas, pCtx] = makeCanvas(512, 512);
  pCtx.fillStyle = '#252a33';
  pCtx.fillRect(0, 0, 512, 512);

  pCtx.strokeStyle = '#f59e0b';
  pCtx.lineWidth = 14;
  pCtx.setLineDash([28, 18]);
  pCtx.beginPath();
  pCtx.arc(256, 256, 212, 0, Math.PI * 2);
  pCtx.stroke();

  pCtx.setLineDash([]);
  pCtx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
  pCtx.lineWidth = 4;
  pCtx.beginPath();
  pCtx.arc(256, 256, 152, 0, Math.PI * 2);
  pCtx.stroke();

  pCtx.fillStyle = '#e2e8f0';
  pCtx.font = 'bold 46px sans-serif';
  pCtx.textAlign = 'center';
  pCtx.textBaseline = 'middle';
  pCtx.fillText('PAD 01', 256, 256);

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
