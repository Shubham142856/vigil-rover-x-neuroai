import { useEffect, useRef, useState } from "react";
import {
  MaleCnsExplorerScene,
  type MaleCnsGraphBundle,
  type MaleCnsVariantKey,
} from "../engine/MaleCnsExplorerScene";

/**
 * Interactive 3D MaleCNS Anatomical Connectome Explorer backed by genuine NPZ matrices
 * exported from data/male-cns-v1.0/cache/. Explicitly separates anatomical/E.6 diagnostic metrics
 * from closed-loop controller validation.
 */
export function MaleCnsExplorerView() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const explorerRef = useRef<MaleCnsExplorerScene | null>(null);
  const [bundle, setBundle] = useState<MaleCnsGraphBundle | null>(null);
  const [variant, setVariant] = useState<MaleCnsVariantKey>("relay_restored_3147");
  const [highlightGroup, setHighlightGroup] = useState<string>("all");

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const explorer = new MaleCnsExplorerScene(el);
    explorerRef.current = explorer;
    explorer.loadBundle().then((b) => {
      setBundle(b);
      explorer.renderVariant("relay_restored_3147", "all");
    });
    return () => {
      explorer.dispose();
      explorerRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (bundle && explorerRef.current) {
      explorerRef.current.renderVariant(variant, highlightGroup);
    }
  }, [bundle, variant, highlightGroup]);

  const activeData = bundle?.variants[variant];
  const full = bundle?.full_traced_summary;

  return (
    <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
      <aside className="side-drawer left" style={{ width: 345 }}>
        <div className="card">
          <h3 className="card-title">Full Anatomical Reference (Verified)</h3>
          <div className="kv-grid">
            <span className="kv-label">Complete Traced CNS</span>
            <span className="kv-val teal">
              {full ? full.total_traced_neurons.toLocaleString() : "165,122"} neurons
            </span>
            <span className="kv-label">Directed Edges (min≥1)</span>
            <span className="kv-val">25.56M</span>
            <span className="kv-label">Original Mode 3</span>
            <span className="kv-val">1,674 neurons · 35,057 edges</span>
            <span className="kv-label">Mode 2 Reduced</span>
            <span className="kv-val">5,177 neurons · 255,448 edges</span>
            <span className="kv-label">Relay-Restored Variant</span>
            <span className="kv-val teal">3,147 neurons · 49,534 edges</span>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title">Select Graph Variant (LOD GPU View)</h3>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {(
              [
                ["mode3", "Original Mode 3 (1,674 · missing relays)"],
                ["relay_restored_3147", "Relay-Restored Variant (3,147 · +1,473 LP)"],
                ["mode2", "Mode 2 Reduced (5,177 · min_syn=3)"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                className={`ui-btn ${variant === k ? "active" : ""}`}
                onClick={() => {
                  setVariant(k);
                  setHighlightGroup("all");
                }}
              >
                {label}
              </button>
            ))}
          </div>
          {activeData && (
            <p style={{ color: "#94a3b8", fontSize: 11, margin: "8px 0 0" }}>
              {activeData.edges_sampled_note}
            </p>
          )}
        </div>

        <div className="card">
          <h3 className="card-title">Population Pathway Highlight</h3>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
            <button
              className={`ui-btn ${highlightGroup === "all" ? "active" : ""}`}
              onClick={() => setHighlightGroup("all")}
            >
              All ({activeData?.n_nodes ?? "..."})
            </button>
            {activeData &&
              Object.entries(activeData.group_counts).map(([gk, cnt]) => {
                const gm = bundle?.group_meta[gk];
                return (
                  <button
                    key={gk}
                    className={`ui-btn ${highlightGroup === gk ? "active" : ""}`}
                    onClick={() => setHighlightGroup(gk)}
                    style={{ borderLeft: `3px solid ${gm?.color ?? "#64748b"}` }}
                  >
                    {gk.replace(/_/g, " ")} ({cnt})
                  </button>
                );
              })}
          </div>
        </div>
      </aside>

      <div ref={containerRef} className="viewport-stage">
        <div className="hud-pill-overlay" style={{ bottom: 14, left: 14 }}>
          <span>Drag to Rotate · Scroll to Zoom · Right-Drag to Pan</span>
          <span>Live Anatomical Node Count: {activeData?.n_nodes.toLocaleString() ?? "..."}</span>
        </div>
      </div>

      <aside className="side-drawer right" style={{ width: 330 }}>
        <div className="card">
          <h3 className="card-title">E.6 Transmission Diagnostic Results</h3>
          <div className="kv-grid">
            <span className="kv-label">T4/T5 Path-Gain Ratio</span>
            <span className="kv-val teal">3.72×</span>
            <span className="kv-label">LC4 / LPLC2 Ratio</span>
            <span className="kv-val">0.69×</span>
            <span className="kv-label">Preregistered ≥5× Gate</span>
            <span className="kv-val red">FAILED (3.72× &lt; 5.0×)</span>
            <span className="kv-label">Directional Readability (Variant)</span>
            <span className="kv-val teal">96.7% (~97%)</span>
            <span className="kv-label">Directional Readability (Mode 3)</span>
            <span className="kv-val">76.6%</span>
          </div>
        </div>

        <div className="disclaimer-box">
          <strong>Scientific Status Notice:</strong> {full?.e6_findings.disclaimer ?? "Frozen E.6 untrained diagnostics ONLY. The 3,147-neuron relay-restored variant has NOT been trained or validated for closed-loop autonomous escape."}
        </div>

        <div className="card">
          <h3 className="card-title">Anatomical Flow Summary</h3>
          <p style={{ color: "#cbd5e1", fontSize: 11.5, lineHeight: 1.5, margin: 0 }}>
            Original Mode 3 retained <strong>0.01%</strong> of full-CNS ≤3-hop T4/T5 → Descending Neuron
            motion flow because lobula-plate projection relays (VS, LPT, LLPC, LPi, HS, LPC) were pruned.
            Adding 1,473 relay neurons restored directional motion readability from 76.6% to 96.7%
            and increased path gain 3.72× without closed-loop retraining.
          </p>
        </div>
      </aside>
    </div>
  );
}
