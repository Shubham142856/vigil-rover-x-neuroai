import { useEffect, useRef } from "react";
import type { OccupancyGridTelemetry } from "../contract/types";

/**
 * Renders genuine metric 2D occupancy grid bytes received from backend telemetry (0=unknown,
 * 1=free, 2=static occupied, 3=dynamic occupied). Displays unavailable state cleanly when null.
 */
export function OccupancyCanvas({ occupancy }: { occupancy: OccupancyGridTelemetry | null }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const cvs = canvasRef.current;
    if (!cvs || !occupancy) return;
    cvs.width = occupancy.cols;
    cvs.height = occupancy.rows;
    const ctx = cvs.getContext("2d");
    if (!ctx) return;

    const raw = atob(occupancy.cells_b64);
    const img = ctx.createImageData(occupancy.cols, occupancy.rows);
    for (let i = 0; i < raw.length && i < occupancy.rows * occupancy.cols; i++) {
      const code = raw.charCodeAt(i);
      let r = 15;
      let g = 23;
      let b = 42;
      if (code === 1) {
        r = 15;
        g = 82;
        b = 76; // free (dark teal)
      } else if (code === 2) {
        r = 226;
        g = 232;
        b = 240; // static occupied
      } else if (code === 3) {
        r = 239;
        g = 68;
        b = 68; // dynamic threat
      }
      const p = i * 4;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [occupancy]);

  if (!occupancy) {
    return (
      <div
        style={{
          height: 88,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "#050911",
          border: "1px dashed rgba(148,163,184,0.22)",
          borderRadius: 5,
          color: "#64748b",
          fontSize: 11,
        }}
      >
        Occupancy Memory: N/A (Backend Sensor Map Offline)
      </div>
    );
  }

  return (
    <canvas
      ref={canvasRef}
      style={{
        width: "100%",
        height: 110,
        imageRendering: "pixelated",
        borderRadius: 5,
        border: "1px solid rgba(148,163,184,0.25)",
      }}
    />
  );
}
