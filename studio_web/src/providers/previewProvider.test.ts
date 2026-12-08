import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { StandalonePreviewProvider } from "./previewProvider";
import type { TelemetryFrame } from "../contract/types";

describe("StandalonePreviewProvider scientific integrity & motion", () => {
  it("reports disconnected preview banner, moves rover in demo cruise, and keeps neural/timing strictly null", async () => {
    const prov = new StandalonePreviewProvider();
    let latest: TelemetryFrame | null = null;
    await prov.connect({
      onTelemetry: (f) => {
        latest = f;
      },
    });
    const ack = await prov.sendCommand({ command: "step", count: 8 });
    expect(ack.ok).toBe(true);
    expect(prov.statusBanner).toContain("VISUAL PREVIEW");
    expect(prov.statusBanner).toContain("DISCONNECTED");
    expect(latest).not.toBeNull();
    expect(latest!.rover.position_pb[0]).toBeGreaterThan(0.02);
    expect(latest!.neural).toBeNull();
    expect(latest!.occupancy).toBeNull();
    expect(latest!.predicted_trajectories).toBeNull();
    expect(latest!.observation.rgb_jpeg_base64).toBeNull();
    expect(latest!.timing.neural_inference_ms).toBeNull();

    // Verify manual forward drive moves rover cleanly
    const xBefore = latest!.rover.position_pb[0];
    await prov.sendCommand({ command: "manual_control", action: "forward", hold_ticks: 6 });
    await prov.sendCommand({ command: "step", count: 5 });
    expect(latest!.rover.position_pb[0]).toBeGreaterThan(xBefore);

    // Reject claiming offline P7.10/MaleCNS controllers inside preview
    const err = await prov.sendCommand({
      command: "select_controller",
      controller_id: "p710_baseline",
      mode: "autonomous",
    });
    expect(err.ok).toBe(false);
    prov.disconnect();
  });

  it("includes non-empty rover & actor trajectories across all recorded_replays.json bundles", () => {
    const repPath = path.resolve(__dirname, "../../public/assets/data/recorded_replays.json");
    const parsed = JSON.parse(fs.readFileSync(repPath, "utf8")) as {
      replays: { tag: string; trajectories: Record<string, { x_m: number; actors: Record<string, [number, number]> }[]> }[];
    };
    expect(parsed.replays.length).toBeGreaterThanOrEqual(3);
    for (const bundle of parsed.replays) {
      const aGo = bundle.trajectories.A_go;
      expect(aGo?.length ?? 0).toBeGreaterThan(5);
      expect(aGo[aGo.length - 1].x_m).toBeGreaterThan(aGo[0].x_m);
    }
  });
});
