import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");

describe("Local bundled 4K asset manifest verification", () => {
  it("verifies every HDRI, PBR map, GLTF model, character GLB, and JSON export exists locally", () => {
    const manifestPath = path.join(ROOT, "ASSET_MANIFEST.json");
    expect(fs.existsSync(manifestPath)).toBe(true);
    const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as {
      hdris: { local_path: string; bytes: number }[];
      textures: { channels: Record<string, { local_path: string; bytes: number }> }[];
      models: { local_path: string; total_bytes: number }[];
      characters: { local_path: string; bytes: number }[];
    };

    expect(manifest.hdris.length).toBeGreaterThanOrEqual(4);
    expect(manifest.textures.length).toBeGreaterThanOrEqual(8);
    expect(manifest.models.length).toBeGreaterThanOrEqual(10);
    expect(manifest.characters.length).toBeGreaterThanOrEqual(3);

    for (const h of manifest.hdris) {
      const p = path.join(ROOT, "public", h.local_path);
      expect(fs.existsSync(p), `Missing HDRI ${p}`).toBe(true);
      expect(fs.statSync(p).size).toBe(h.bytes);
    }
    for (const t of manifest.textures) {
      for (const ch of Object.values(t.channels)) {
        const p = path.join(ROOT, "public", ch.local_path);
        expect(fs.existsSync(p), `Missing texture ${p}`).toBe(true);
        expect(fs.statSync(p).size).toBe(ch.bytes);
      }
    }
    for (const m of manifest.models) {
      const p = path.join(ROOT, "public", m.local_path);
      expect(fs.existsSync(p), `Missing GLTF model ${p}`).toBe(true);
      expect(fs.statSync(p).size).toBeGreaterThan(500);
    }
    for (const c of manifest.characters) {
      const p = path.join(ROOT, "public", c.local_path);
      expect(fs.existsSync(p), `Missing GLB character ${p}`).toBe(true);
      expect(fs.statSync(p).size).toBe(c.bytes);
    }

    // Also verify repository-exported MaleCNS & E5 replay JSON data
    const maleCnsJson = path.join(ROOT, "public", "assets/data/malecns_graphs.json");
    const replaysJson = path.join(ROOT, "public", "assets/data/recorded_replays.json");
    expect(fs.existsSync(maleCnsJson)).toBe(true);
    expect(fs.existsSync(replaysJson)).toBe(true);
    expect(fs.statSync(maleCnsJson).size).toBeGreaterThan(100_000);
    expect(fs.statSync(replaysJson).size).toBeGreaterThan(500_000);
  });
});
