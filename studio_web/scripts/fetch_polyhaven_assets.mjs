import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";

const ROOT = path.resolve(import.meta.dirname, "..");
const ASSET_DIR = path.join(ROOT, "public", "assets");

const HDRI_SPECS = [
  { slug: "belfast_sunset_puresky", res: "2k", role: "Primary golden-hour university campus sky & reflections HDRI" },
  { slug: "urban_courtyard", res: "1k", role: "Balanced overcast/daylight campus HDRI environment" },
  { slug: "courtyard_night", res: "1k", role: "Night urban campus lighting and reflections HDRI" },
  { slug: "empty_warehouse_01", res: "1k", role: "Secondary industrial warehouse interior HDRI" },
];

const TEXTURE_SPECS = [
  { slug: "concrete_tiles", role: "Campus plaza rectangular stone tiles with mortar joints" },
  { slug: "concrete_tile_facade", role: "Modern university concrete/stone facade cladding" },
  { slug: "asphalt_02", role: "Campus roadway weathered asphalt PBR set" },
  { slug: "brick_pavement_02", role: "Campus brick walkways & raised planter walls PBR set" },
  { slug: "concrete_floor_02", role: "Sidewalks, architectural plinths & warehouse floor slab PBR set" },
  { slug: "grass_path_3", role: "Campus planter beds & outer lawn ground PBR set" },
  { slug: "metal_plate", role: "VIGIL X rover anodized chassis & dark architectural mullions PBR set" },
  { slug: "wood_planks", role: "Slatted benches, warehouse pallets, and crates PBR set" },
];

const MODEL_SPECS = [
  { slug: "painted_wooden_bench", role: "Campus promenade bench", scale_m: "~1.6m width", collision: "decorative_outside_arena" },
  { slug: "modular_street_seating", role: "Modern concrete & timber campus quad seating", scale_m: "~2.0m bench", collision: "decorative_outside_arena" },
  { slug: "street_lamp_01", role: "Campus avenue lamppost", scale_m: "~4.2m height", collision: "decorative_outside_arena" },
  { slug: "planter_box_01", role: "Concrete/wood campus planter box", scale_m: "~1.2m box", collision: "decorative_outside_arena" },
  { slug: "planter_box_02", role: "Rectangular architectural campus planter", scale_m: "~1.4m planter", collision: "decorative_outside_arena" },
  { slug: "periwinkle_plant", role: "Flowering planter foliage cluster", scale_m: "~0.5m bush", collision: "decorative_only" },
  { slug: "nettle_plant", role: "Detailed botanical planter shrub foliage", scale_m: "~0.5m shrub", collision: "decorative_only" },
  { slug: "dry_quiver_leaf", role: "Fallen autumn leaves for wet plaza scattering", scale_m: "~0.08m leaf", collision: "decorative_only" },
  { slug: "wooden_crate_01", role: "Industrial crate / navigation obstacle", scale_m: "~0.6m cube", collision: "matches_pybullet_box_when_spawned" },
  { slug: "Barrel_01", role: "Warehouse drum prop", scale_m: "~0.9m drum", collision: "decorative_only" },
];

const CHARACTER_SPECS = [
  {
    slug: "Soldier",
    file: "Soldier.glb",
    url: "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Soldier.glb",
    license: "CC0 / Three.js MIT Examples (Mixamo source)",
    animations: ["Idle", "Run", "TPose", "Walk"],
    role: "Rigged articulated walking pedestrian",
  },
  {
    slug: "Michelle",
    file: "Michelle.glb",
    url: "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Michelle.glb",
    license: "Three.js MIT Examples (Mixamo source)",
    animations: ["Samba/Walk clip embedded in GLB"],
    role: "Rigged civilian campus pedestrian",
  },
  {
    slug: "CesiumMan",
    file: "CesiumMan.glb",
    url: "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CesiumMan/glTF-Binary/CesiumMan.glb",
    license: "CC-BY-4.0 / Khronos glTF Sample Assets",
    animations: ["Walk cycle clip"],
    role: "Rigged walking human pedestrian (campus crossing)",
  },
];

async function downloadFile(url, dest) {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  if (fs.existsSync(dest) && fs.statSync(dest).size > 256) {
    const buf = fs.readFileSync(dest);
    return { bytes: buf.length, sha256: crypto.createHash("sha256").update(buf).digest("hex"), cached: true };
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  const arr = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(dest, arr);
  return { bytes: arr.length, sha256: crypto.createHash("sha256").update(arr).digest("hex"), cached: false };
}

function pickTexUrl(filesObj, channelCandidates) {
  for (const ch of channelCandidates) {
    const node = filesObj[ch];
    if (!node || !node["1k"]) continue;
    const jpg = node["1k"].jpg;
    const png = node["1k"].png;
    if (jpg?.url) return { url: jpg.url, ext: "jpg", channel: ch };
    if (png?.url) return { url: png.url, ext: "png", channel: ch };
  }
  return null;
}

async function main() {
  const manifest = {
    generated_at: new Date().toISOString(),
    notes: "All assets cached locally under studio_web/public/assets/ for zero-network offline 4K execution.",
    hdris: [],
    textures: [],
    models: [],
    characters: [],
  };

  for (const item of HDRI_SPECS) {
    const info = await (await fetch(`https://api.polyhaven.com/files/${item.slug}`)).json();
    const hdrUrl = info?.hdri?.[item.res]?.hdr?.url;
    if (!hdrUrl) throw new Error(`Missing ${item.res} hdr URL for ${item.slug}`);
    const rel = `assets/hdri/${item.slug}_${item.res}.hdr`;
    const meta = await downloadFile(hdrUrl, path.join(ROOT, "public", rel));
    manifest.hdris.push({
      slug: item.slug,
      resolution: item.res,
      role: item.role,
      license: "CC0-1.0 (Poly Haven)",
      source_url: `https://polyhaven.com/a/${item.slug}`,
      download_url: hdrUrl,
      local_path: rel,
      bytes: meta.bytes,
      sha256: meta.sha256,
    });
    console.log(`HDRI ${item.slug}_${item.res}: ${(meta.bytes / 1048576).toFixed(2)} MB (${meta.cached ? "cached" : "fetched"})`);
  }

  for (const item of TEXTURE_SPECS) {
    const info = await (await fetch(`https://api.polyhaven.com/files/${item.slug}`)).json();
    const diff = pickTexUrl(info, ["Diffuse", "diffuse", "col"]);
    const nor = pickTexUrl(info, ["nor_gl", "Nor_GL", "normal"]);
    const rough = pickTexUrl(info, ["Rough", "rough"]);
    if (!diff || !nor || !rough) {
      throw new Error(`Missing PBR channels for ${item.slug}: keys=${Object.keys(info).join(",")}`);
    }
    const channels = {};
    for (const [key, ch] of Object.entries({ diffuse: diff, normal: nor, roughness: rough })) {
      const rel = `assets/textures/${item.slug}/${key}.${ch.ext}`;
      const meta = await downloadFile(ch.url, path.join(ROOT, "public", rel));
      channels[key] = { local_path: rel, download_url: ch.url, bytes: meta.bytes, sha256: meta.sha256 };
    }
    manifest.textures.push({
      slug: item.slug,
      resolution: "1k",
      role: item.role,
      license: "CC0-1.0 (Poly Haven)",
      source_url: `https://polyhaven.com/a/${item.slug}`,
      channels,
    });
    console.log(`TEX  ${item.slug}: OK`);
  }

  for (const item of MODEL_SPECS) {
    const info = await (await fetch(`https://api.polyhaven.com/files/${item.slug}`)).json();
    const gltfNode = info?.gltf?.["1k"]?.gltf;
    if (!gltfNode?.url) throw new Error(`Missing 1k gltf for ${item.slug}`);
    const baseRel = `assets/models/${item.slug}`;
    const mainRel = `${baseRel}/${item.slug}_1k.gltf`;
    const mainMeta = await downloadFile(gltfNode.url, path.join(ROOT, "public", mainRel));
    let totalBytes = mainMeta.bytes;
    const includes = gltfNode.include || {};
    for (const [incRel, incData] of Object.entries(includes)) {
      const target = path.join(ROOT, "public", baseRel, incRel);
      const m = await downloadFile(incData.url, target);
      totalBytes += m.bytes;
    }
    manifest.models.push({
      slug: item.slug,
      role: item.role,
      license: "CC0-1.0 (Poly Haven)",
      source_url: `https://polyhaven.com/a/${item.slug}`,
      local_path: mainRel,
      physical_scale: item.scale_m,
      texture_resolution: "1k",
      collision_correspondence: item.collision,
      total_bytes: totalBytes,
      include_count: Object.keys(includes).length,
    });
    console.log(`MODL ${item.slug}: ${(totalBytes / 1048576).toFixed(2)} MB (${Object.keys(includes).length} includes)`);
  }

  for (const ch of CHARACTER_SPECS) {
    const rel = `assets/characters/${ch.file}`;
    const meta = await downloadFile(ch.url, path.join(ROOT, "public", rel));
    manifest.characters.push({
      slug: ch.slug,
      role: ch.role,
      license: ch.license,
      source_url: ch.url,
      local_path: rel,
      animations: ch.animations,
      bytes: meta.bytes,
      sha256: meta.sha256,
    });
    console.log(`CHAR ${ch.file}: ${(meta.bytes / 1048576).toFixed(2)} MB (${meta.cached ? "cached" : "fetched"})`);
  }

  fs.mkdirSync(path.join(ASSET_DIR, "animations"), { recursive: true });
  fs.writeFileSync(path.join(ROOT, "ASSET_MANIFEST.json"), JSON.stringify(manifest, null, 2), "utf8");
  console.log("UPDATED ASSET_MANIFEST.json COMPLETE");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
