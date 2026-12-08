import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  Download,
  Eye,
  Maximize2,
  Minimize2,
  Network,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Sliders,
  StepForward,
} from "lucide-react";

import type {
  CommandPayload,
  EnvironmentManifest,
  RoverAction,
  SimulationCapabilities,
  SimulationMode,
  TelemetryFrame,
} from "./contract/types";
import { formatMaybe, normalizeImageDataUri } from "./contract/coords";
import {
  SimulationEngine,
  type CameraMode,
  type QualityPreset,
  type RenderPerfStats,
  type ResolutionOption,
} from "./engine/SimulationEngine";
import { StandalonePreviewProvider } from "./providers/previewProvider";
import { RecordedReplayProvider } from "./providers/replayProvider";
import { LiveWebSocketProvider } from "./providers/liveProvider";
import type { SimulationProvider } from "./providers/provider";
import { OccupancyCanvas } from "./components/OccupancyCanvas";
import { MaleCnsExplorerView } from "./components/MaleCnsExplorerView";

type AppTab = "simulation" | "malecns" | "escape";
type PlacementMode = "none" | "goal" | "static_obstacle" | "moving_cart" | "pedestrian";

export function App() {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<SimulationEngine | null>(null);
  const providerRef = useRef<SimulationProvider | null>(null);

  const [tab, setTab] = useState<AppTab>("simulation");
  const [simMode, setSimMode] = useState<SimulationMode>("preview");
  const [connected, setConnected] = useState(false);
  const [bannerText, setBannerText] = useState("VISUAL PREVIEW — PHYSICS BACKEND DISCONNECTED");
  const [caps, setCaps] = useState<SimulationCapabilities | null>(null);
  const [manifest, setManifest] = useState<EnvironmentManifest | null>(null);
  const [frame, setFrame] = useState<TelemetryFrame | null>(null);
  const [perf, setPerf] = useState<RenderPerfStats | null>(null);

  const [cameraMode, setCameraMode] = useState<CameraMode>("chase");
  const [quality, setQuality] = useState<QualityPreset>("High");
  const [resolution, setResolution] = useState<ResolutionOption>("1920x1080");
  const [playbackSpeed, setPlaybackSpeed] = useState(1.0);
  const [nightMode, setNightMode] = useState(false);
  const [wetPavement, setWetPavement] = useState(true);
  const [showFrustum, setShowFrustum] = useState(false);
  const [showFovFan, setShowFovFan] = useState(true);
  const [showTrail, setShowTrail] = useState(true);
  const [panelsOpen, setPanelsOpen] = useState(true);
  const [fullscreen, setFullscreen] = useState(false);
  const [placementMode, setPlacementMode] = useState<PlacementMode>("none");
  const [lastCmdMsg, setLastCmdMsg] = useState<string>("");
  const [neuralHist, setNeuralHist] = useState<{ t4t5: number[]; loom: number[]; cx: number[]; dn: number[] }>({
    t4t5: [],
    loom: [],
    cx: [],
    dn: [],
  });

  // Replay branch selector state
  const [replayTag, setReplayTag] = useState("rep_pedestrian_cart_corridor");
  const [replayBranch, setReplayBranch] = useState<"A_go" | "A_wait" | "B_go" | "B_wait">("A_go");

  // Active escape threat customization state
  const [threatSpeed, setThreatSpeed] = useState(0.52);
  const [threatDir, setThreatDir] = useState<1 | -1>(-1);
  const [threatDist, setThreatDist] = useState(1.15);

  const sendCommand = useCallback(async (payload: CommandPayload) => {
    const prov = providerRef.current;
    if (!prov) return;
    const resp = await prov.sendCommand(payload);
    setLastCmdMsg(resp.ok ? resp.message ?? `${resp.command} ok` : `ERROR (${resp.code}): ${resp.error}`);
  }, []);

  // Initialize Three.js WebGL2 Engine once; guard disposed state against StrictMode double-invoke
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const engine = new SimulationEngine(el, (stats) => setPerf(stats));
    engineRef.current = engine;
    void engine.initialize();
    return () => {
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  // Keep engine synced whenever manifest updates even across async engine startup
  useEffect(() => {
    if (manifest && engineRef.current) {
      engineRef.current.applyManifest(manifest);
    }
  }, [manifest]);

  // Connect selected SimulationProvider cleanly whenever simMode changes
  useEffect(() => {
    providerRef.current?.disconnect();
    let provider: SimulationProvider;
    if (simMode === "live") {
      provider = new LiveWebSocketProvider();
    } else if (simMode === "replay") {
      provider = new RecordedReplayProvider();
    } else {
      provider = new StandalonePreviewProvider();
    }
    providerRef.current = provider;
    setFrame(null);
    setNeuralHist({ t4t5: [], loom: [], cx: [], dn: [] });
    setLastCmdMsg("");

    void provider.connect({
      onConnectionChange: (isConn, txt) => {
        setConnected(isConn);
        setBannerText(txt);
      },
      onHandshake: (c, m) => {
        setCaps(c);
        setManifest(m);
        engineRef.current?.applyManifest(m);
      },
      onManifest: (m) => {
        setManifest(m);
        engineRef.current?.applyManifest(m);
      },
      onTelemetry: (tf) => {
        setFrame(tf);
        engineRef.current?.applyTelemetry(tf);
        setNeuralHist((prev) => {
          const pushVal = (arr: number[], v: number | null | undefined) => {
            if (v === null || v === undefined || Number.isNaN(v)) return arr;
            const next = [...arr, v];
            return next.length > 48 ? next.slice(next.length - 48) : next;
          };
          const t4t5Mean = tf.neural?.t4_t5_spatial_13
            ? tf.neural.t4_t5_spatial_13.reduce((a, b) => a + Math.abs(b), 0) / tf.neural.t4_t5_spatial_13.length
            : null;
          const dnVal = tf.neural?.malecns_summary?.descending_readout?.go_logit ?? null;
          return {
            t4t5: pushVal(prev.t4t5, t4t5Mean),
            loom: pushVal(prev.loom, tf.neural?.lplc2_residual_looming ?? tf.neural?.lc4_raw_looming),
            cx: pushVal(prev.cx, tf.neural?.cx_heading_rad),
            dn: pushVal(prev.dn, dnVal),
          };
        });
      },
    });

    return () => {
      provider.disconnect();
    };
  }, [simMode]);

  // Ground click handler for interactive Goal & Obstacle placement
  useEffect(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (placementMode === "none") {
      engine.setPlacementHandler(null, false);
      return;
    }
    engine.setPlacementHandler(([xPb, yPb]) => {
      if (placementMode === "goal") {
        void sendCommand({ command: "reposition_goal", goal_pb: [xPb, yPb] });
      } else if (placementMode === "static_obstacle") {
        void sendCommand({
          command: "spawn_obstacle",
          kind: "static_obstacle",
          position_pb: [xPb, yPb],
          half_extents_m: [0.08, 0.08, 0.14],
        });
      } else if (placementMode === "moving_cart") {
        void sendCommand({
          command: "spawn_obstacle",
          kind: "cart",
          position_pb: [xPb, yPb],
          half_extents_m: [0.16, 0.14, 0.28],
          motion_spec: { kind: "linear_patrol", axis: "y", speed_m_s: 0.35, span_m: 0.7, direction: -1 },
        });
      } else if (placementMode === "pedestrian") {
        void sendCommand({
          command: "spawn_obstacle",
          kind: "pedestrian",
          position_pb: [xPb, yPb],
          motion_spec: { kind: "linear_patrol", axis: "y", speed_m_s: 0.42, span_m: 0.85, direction: 1 },
        });
      }
      setPlacementMode("none");
    }, true);
  }, [placementMode, sendCommand]);

  // Keyboard rover manual drive (WASD + Space) supporting smooth continuous holds
  useEffect(() => {
    const heldCodes = new Set<string>();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (!["KeyW", "KeyS", "KeyA", "KeyD", "Space"].includes(e.code)) return;
      heldCodes.add(e.code);
      if (e.code === "KeyW") void sendCommand({ command: "manual_control", action: "forward", hold_ticks: 40 });
      else if (e.code === "KeyS") void sendCommand({ command: "manual_control", action: "slow", hold_ticks: 40 });
      else if (e.code === "KeyA") void sendCommand({ command: "manual_control", action: "left", hold_ticks: 40 });
      else if (e.code === "KeyD") void sendCommand({ command: "manual_control", action: "right", hold_ticks: 40 });
      else if (e.code === "Space") void sendCommand({ command: "manual_control", action: "brake", hold_ticks: 20 });
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (!heldCodes.delete(e.code)) return;
      if (heldCodes.size === 0 && simMode === "preview") {
        void sendCommand({ command: "manual_control", action: "brake", hold_ticks: 10 });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [sendCommand, simMode]);

  const toggleFullscreen = async () => {
    if (!document.fullscreenElement) {
      await document.documentElement.requestFullscreen();
      setFullscreen(true);
    } else {
      await document.exitFullscreen();
      setFullscreen(false);
    }
  };

  const handleCapturePng = () => {
    const dataUrl = engineRef.current?.captureScreenshotPng();
    if (!dataUrl) return;
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = `vigil_aurora_${resolution}_${quality.replace(/\s+/g, "_")}.png`;
    a.click();
  };

  const openEscapeTab = () => {
    setTab("escape");
    if (simMode === "preview") {
      void sendCommand({ command: "select_scene", scene_id: "active_escape_threat" });
    }
  };

  const applyEscapeThreatConfig = (newSpeed: number, newDir: 1 | -1, newDist: number) => {
    setThreatSpeed(newSpeed);
    setThreatDir(newDir);
    setThreatDist(newDist);
    const entId = frame?.entities[0]?.entity_id ?? "threat_0";
    void sendCommand({
      command: "configure_moving_obstacle",
      entity_id: entId,
      speed_m_s: newSpeed,
      direction: newDir,
      position_pb: [newDist, -0.55 * newDir],
    });
  };

  const bannerClass = useMemo(() => {
    if (simMode === "preview") return "mode-banner preview";
    if (simMode === "replay") return "mode-banner replay";
    return connected ? "mode-banner live-ok" : "mode-banner live-warn";
  }, [simMode, connected]);

  const activeSpeedMps = frame
    ? Math.hypot(frame.rover.linear_velocity_pb[0], frame.rover.linear_velocity_pb[1])
    : null;
  const onboardCamSrc = normalizeImageDataUri(frame?.observation.rgb_jpeg_base64);
  const t4t5Arr = frame?.neural?.t4_t5_spatial_13 ?? null;
  const maxT4T5 = t4t5Arr ? Math.max(0.1, ...t4t5Arr.map((x) => Math.abs(x))) : 1;

  return (
    <div className="app-shell">
      {/* TOP BAR */}
      <header className="top-bar">
        <div className="brand-group">
          <span className="brand-title">
            VIGIL <span className="brand-accent">X</span> · AURORA 4K
          </span>
          <span className={bannerClass} data-testid="mode-banner">
            {bannerText}
          </span>
        </div>

        <div className="tab-row">
          <button className={`ui-btn ${tab === "simulation" ? "active" : ""}`} onClick={() => setTab("simulation")}>
            <Eye size={13} /> Simulation
          </button>
          <button className={`ui-btn ${tab === "escape" ? "warn-active" : ""}`} onClick={openEscapeTab}>
            <ShieldAlert size={13} /> Active Escape
          </button>
          <button className={`ui-btn ${tab === "malecns" ? "active" : ""}`} onClick={() => setTab("malecns")}>
            <Network size={13} /> MaleCNS (165k)
          </button>
        </div>

        {tab !== "malecns" && (
          <div className="cam-row">
            {(
              [
                ["chase", "Chase"],
                ["orbit", "Orbit"],
                ["fpv", "FPV 66°"],
                ["topdown", "Top-Down"],
                ["freeflight", "Free"],
                ["inspection", "Inspect"],
              ] as const
            ).map(([m, lbl]) => (
              <button
                key={m}
                className={`ui-btn ${cameraMode === m ? "active" : ""}`}
                onClick={() => {
                  setCameraMode(m);
                  engineRef.current?.setCameraMode(m);
                }}
              >
                <Camera size={12} /> {lbl}
              </button>
            ))}
          </div>
        )}

        <div className="action-row">
          <button className="ui-btn" onClick={() => setPanelsOpen((p) => !p)} title="Toggle Research Drawers">
            <Sliders size={13} /> {panelsOpen ? "Hide HUD" : "Show HUD"}
          </button>
          <button className="ui-btn" onClick={handleCapturePng} title="Save Native Buffer PNG">
            <Download size={13} /> {resolution === "3840x2160" ? "4K PNG" : "PNG"}
          </button>
          <button className="ui-btn" onClick={() => void toggleFullscreen()} title="Fullscreen Presentation">
            {fullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
          </button>
        </div>
      </header>

      {/* MAIN WORKSPACE (kept mounted across tab switches so WebGL2 canvas never shrinks to 0x0) */}
      {tab === "malecns" && <MaleCnsExplorerView />}
      <div className="workspace" style={{ display: tab === "malecns" ? "none" : "flex" }}>
          {/* LEFT CONTROL DRAWER */}
          {panelsOpen && (
            <aside className="side-drawer left">
              {/* Data Mode */}
              <div className="card">
                <h3 className="card-title">Simulation Provider</h3>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 4 }}>
                  {(["preview", "replay", "live"] as const).map((m) => (
                    <button
                      key={m}
                      className={`ui-btn ${simMode === m ? "active" : ""}`}
                      onClick={() => setSimMode(m)}
                      style={{ justifyContent: "center", textTransform: "capitalize" }}
                    >
                      {m}
                    </button>
                  ))}
                </div>
                {simMode === "replay" && (
                  <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 5 }}>
                    <select
                      className="ui-select"
                      value={replayTag}
                      onChange={(e) => {
                        setReplayTag(e.target.value);
                        providerRef.current?.selectReplayVariant?.(e.target.value, replayBranch);
                      }}
                    >
                      <option value="rep_pedestrian_cart_corridor">Pedestrian Corridor (E5)</option>
                      <option value="rep_patrol_reversal_rail">Patrol Reversal Rail (E5)</option>
                      <option value="rep_two_actor_scissors">Two-Actor Scissors (E5)</option>
                    </select>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 4 }}>
                      {(["A_go", "A_wait", "B_go", "B_wait"] as const).map((bk) => (
                        <button
                          key={bk}
                          className={`ui-btn ${replayBranch === bk ? "active" : ""}`}
                          onClick={() => {
                            setReplayBranch(bk);
                            providerRef.current?.selectReplayVariant?.(replayTag, bk);
                          }}
                          style={{ justifyContent: "center" }}
                        >
                          {bk}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Transport */}
              <div className="card">
                <h3 className="card-title">
                  <span>Transport &amp; Speed</span>
                  <span className="tag-badge">{frame?.status ?? "idle"}</span>
                </h3>
                <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                  <button className="ui-btn" onClick={() => void sendCommand({ command: "start" })}>
                    <Play size={12} /> Start
                  </button>
                  <button className="ui-btn" onClick={() => void sendCommand({ command: "pause" })}>
                    <Pause size={12} /> Pause
                  </button>
                  <button className="ui-btn" onClick={() => void sendCommand({ command: "step", count: 1 })}>
                    <StepForward size={12} /> Step
                  </button>
                  <button className="ui-btn" onClick={() => void sendCommand({ command: "reset" })}>
                    <RotateCcw size={12} /> Reset
                  </button>
                </div>
                <div className="slider-row">
                  <label>
                    <span>Playback Rate</span>
                    <span>{playbackSpeed.toFixed(2)}×</span>
                  </label>
                  <input
                    type="range"
                    min={0.25}
                    max={2.5}
                    step={0.25}
                    value={playbackSpeed}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setPlaybackSpeed(v);
                      providerRef.current?.setPlaybackRate?.(v);
                    }}
                  />
                </div>
                {simMode === "live" && connected && frame?.status && frame.status !== "running" && (
                  <p style={{ margin: "6px 0 0", fontSize: 10.5, color: frame.status === "collided" ? "#fda4af" : "#94a3b8" }}>
                    {frame.status === "idle"
                      ? "Backend idle at tick 0 — click Start to run episode."
                      : `Backend ${frame.status} at tick ${frame.tick} — click Reset or Start for a new run.`}
                  </p>
                )}
              </div>

              {/* Active Escape Specific Controls */}
              {tab === "escape" && (
                <div className="card" style={{ borderColor: "rgba(245,158,11,0.45)" }}>
                  <h3 className="card-title">Active Escape Threat Parameters</h3>
                  <div className="disclaimer-box" style={{ marginBottom: 8 }}>
                    AEGIS remains experimental and unvalidated. Live outcomes reflect actual controller execution without scripted avoidance.
                  </div>
                  <div className="slider-row">
                    <label><span>Threat Speed</span><span>{threatSpeed.toFixed(2)} m/s</span></label>
                    <input
                      type="range"
                      min={0.15}
                      max={0.95}
                      step={0.05}
                      value={threatSpeed}
                      onChange={(e) => applyEscapeThreatConfig(Number(e.target.value), threatDir, threatDist)}
                    />
                  </div>
                  <div className="slider-row">
                    <label><span>Threat Longitudinal Depth (x_pb)</span><span>{threatDist.toFixed(2)} m</span></label>
                    <input
                      type="range"
                      min={0.65}
                      max={1.8}
                      step={0.05}
                      value={threatDist}
                      onChange={(e) => applyEscapeThreatConfig(threatSpeed, threatDir, Number(e.target.value))}
                    />
                  </div>
                  <div style={{ display: "flex", gap: 4, marginTop: 6 }}>
                    <button
                      className={`ui-btn ${threatDir === -1 ? "active" : ""}`}
                      onClick={() => applyEscapeThreatConfig(threatSpeed, -1, threatDist)}
                    >
                      From Left (dir -1)
                    </button>
                    <button
                      className={`ui-btn ${threatDir === 1 ? "active" : ""}`}
                      onClick={() => applyEscapeThreatConfig(threatSpeed, 1, threatDist)}
                    >
                      From Right (dir +1)
                    </button>
                  </div>
                </div>
              )}

              {/* Scene, Environment & Interactive Placement */}
              <div className="card">
                <h3 className="card-title">Scene &amp; World Mutation</h3>
                <select
                  className="ui-select"
                  style={{ width: "100%", marginBottom: 6 }}
                  value={manifest?.scene_id ?? "urban_campus_crossing"}
                  disabled={simMode === "replay"}
                  onChange={(e) => void sendCommand({ command: "select_scene", scene_id: e.target.value })}
                >
                  {(caps?.supported_scenes ?? ["urban_campus_crossing", "active_escape_threat", "industrial_warehouse"]).map(
                    (sc) => (
                      <option key={sc} value={sc}>
                        {sc}
                      </option>
                    )
                  )}
                </select>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, marginBottom: 6 }}>
                  <button
                    className={`ui-btn ${placementMode === "goal" ? "warn-active" : ""}`}
                    disabled={!caps?.supports_goal_reposition}
                    onClick={() => setPlacementMode((p) => (p === "goal" ? "none" : "goal"))}
                  >
                    Set Goal (Click)
                  </button>
                  <button
                    className={`ui-btn ${placementMode === "static_obstacle" ? "warn-active" : ""}`}
                    disabled={!caps?.supports_obstacle_spawn}
                    onClick={() => setPlacementMode((p) => (p === "static_obstacle" ? "none" : "static_obstacle"))}
                  >
                    + Static Box
                  </button>
                  <button
                    className={`ui-btn ${placementMode === "moving_cart" ? "warn-active" : ""}`}
                    disabled={!caps?.supports_obstacle_spawn}
                    onClick={() => setPlacementMode((p) => (p === "moving_cart" ? "none" : "moving_cart"))}
                  >
                    + Moving Cart
                  </button>
                  <button
                    className={`ui-btn ${placementMode === "pedestrian" ? "warn-active" : ""}`}
                    disabled={!caps?.supports_obstacle_spawn}
                    onClick={() => setPlacementMode((p) => (p === "pedestrian" ? "none" : "pedestrian"))}
                  >
                    + Pedestrian
                  </button>
                </div>

                {/* Manage existing removable dynamic/static entities */}
                {manifest && manifest.entities.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                    {manifest.entities.slice(0, 4).map((ent) => (
                      <div key={ent.entity_id} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11 }}>
                        <span style={{ color: "#cbd5e1", overflow: "hidden", textOverflow: "ellipsis" }}>{ent.entity_id}</span>
                        <div style={{ display: "flex", gap: 3 }}>
                          {ent.motion_spec && (
                            <button
                              className="ui-btn"
                              disabled={!caps?.supports_dynamic_config}
                              onClick={() =>
                                void sendCommand({
                                  command: "configure_moving_obstacle",
                                  entity_id: ent.entity_id,
                                  direction: ent.motion_spec?.direction === 1 ? -1 : 1,
                                })
                              }
                            >
                              Flip
                            </button>
                          )}
                          <button
                            className="ui-btn danger-btn"
                            disabled={!caps?.supports_obstacle_spawn}
                            onClick={() => void sendCommand({ command: "remove_obstacle", entity_id: ent.entity_id })}
                          >
                            Rm
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Controller & Manual Drive */}
              <div className="card">
                <h3 className="card-title">Controller &amp; Manual Drive</h3>
                <select
                  className="ui-select"
                  style={{ width: "100%" }}
                  value={frame?.controller_id ?? (simMode === "preview" ? "preview_demo_patrol" : "p710_baseline")}
                  onChange={(e) =>
                    void sendCommand({
                      command: "select_controller",
                      controller_id: e.target.value,
                      mode: e.target.value.includes("manual") ? "manual" : "autonomous",
                    })
                  }
                >
                  {(caps?.supported_controllers ?? []).map((c) => (
                    <option key={c.id} value={c.id} disabled={!c.available}>
                      {c.label} {!c.available ? "(Offline)" : ""}
                    </option>
                  ))}
                </select>
                <div className="dpad-grid">
                  <div />
                  <button
                    className="ui-btn"
                    disabled={!caps?.supports_manual_control}
                    onClick={() => void sendCommand({ command: "manual_control", action: "forward" as RoverAction, hold_ticks: 12 })}
                    style={{ justifyContent: "center" }}
                  >
                    W · Fwd
                  </button>
                  <div />
                  <button
                    className="ui-btn"
                    disabled={!caps?.supports_manual_control}
                    onClick={() => void sendCommand({ command: "manual_control", action: "left" as RoverAction, hold_ticks: 8 })}
                    style={{ justifyContent: "center" }}
                  >
                    A · Left
                  </button>
                  <button
                    className="ui-btn danger-btn"
                    disabled={!caps?.supports_manual_control}
                    onClick={() => void sendCommand({ command: "manual_control", action: "brake" as RoverAction, hold_ticks: 10 })}
                    style={{ justifyContent: "center" }}
                  >
                    Brake
                  </button>
                  <button
                    className="ui-btn"
                    disabled={!caps?.supports_manual_control}
                    onClick={() => void sendCommand({ command: "manual_control", action: "right" as RoverAction, hold_ticks: 8 })}
                    style={{ justifyContent: "center" }}
                  >
                    D · Right
                  </button>
                </div>
              </div>

              {/* Graphics Quality, Native 4K Resolution & Atmosphere */}
              <div className="card">
                <h3 className="card-title">4K Rendering &amp; Atmosphere</h3>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 6 }}>
                  <select
                    className="ui-select"
                    value={quality}
                    onChange={(e) => {
                      const q = e.target.value as QualityPreset;
                      setQuality(q);
                      engineRef.current?.applyQualityPreset(q);
                    }}
                  >
                    {(["Performance", "Balanced", "High", "Ultra", "4K Cinematic"] as const).map((q) => (
                      <option key={q} value={q}>{q}</option>
                    ))}
                  </select>
                  <select
                    className="ui-select"
                    value={resolution}
                    onChange={(e) => {
                      const r = e.target.value as ResolutionOption;
                      setResolution(r);
                      engineRef.current?.applyResolution(r);
                    }}
                  >
                    {(["1280x720", "1920x1080", "2560x1440", "3840x2160"] as const).map((r) => (
                      <option key={r} value={r}>{r}</option>
                    ))}
                  </select>
                </div>
                <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                  <button
                    className={`ui-btn ${nightMode ? "active" : ""}`}
                    onClick={() => {
                      const nxt = !nightMode;
                      setNightMode(nxt);
                      engineRef.current?.setNightMode(nxt);
                    }}
                  >
                    Night Lighting
                  </button>
                  <button
                    className={`ui-btn ${wetPavement ? "active" : ""}`}
                    onClick={() => {
                      const nxt = !wetPavement;
                      setWetPavement(nxt);
                      engineRef.current?.setWetPavement(nxt);
                    }}
                  >
                    Wet Pavement
                  </button>
                  <button
                    className={`ui-btn ${showFovFan ? "active" : ""}`}
                    onClick={() => {
                      const nxt = !showFovFan;
                      setShowFovFan(nxt);
                      engineRef.current?.setOverlays({ showFovFan: nxt });
                    }}
                  >
                    FOV Cone
                  </button>
                  <button
                    className={`ui-btn ${showFrustum ? "active" : ""}`}
                    onClick={() => {
                      const nxt = !showFrustum;
                      setShowFrustum(nxt);
                      engineRef.current?.setOverlays({ showFrustum: nxt });
                    }}
                  >
                    66° Wire
                  </button>
                  <button
                    className={`ui-btn ${showTrail ? "active" : ""}`}
                    onClick={() => {
                      const nxt = !showTrail;
                      setShowTrail(nxt);
                      engineRef.current?.setOverlays({ showTrail: nxt });
                    }}
                  >
                    Path Trail
                  </button>
                </div>
                {lastCmdMsg && (
                  <p style={{ margin: "6px 0 0", fontSize: 10.5, color: "#94a3b8" }}>
                    Last Ack: {lastCmdMsg}
                  </p>
                )}
              </div>
            </aside>
          )}

          {/* MAIN 3D VIEWPORT */}
          <div ref={viewportRef} className="viewport-stage">
            {simMode === "live" && !connected && (
              <div
                style={{
                  position: "absolute",
                  top: 12,
                  right: 12,
                  maxWidth: 340,
                  background: "rgba(127, 29, 29, 0.88)",
                  border: "1px solid rgba(248, 113, 113, 0.6)",
                  borderRadius: 6,
                  padding: "7px 11px",
                  fontSize: 11,
                  color: "#fecaca",
                  zIndex: 15,
                }}
              >
                <strong>Live PyBullet Backend Offline (`ws://127.0.0.1:8765/ws/telemetry`)</strong>
                <div style={{ marginTop: 2, color: "#fca5a5" }}>
                  Visual environment preserved; physical entities frozen and neural/camera channels marked N/A until backend server connects.
                </div>
              </div>
            )}
            {placementMode !== "none" && (
              <div
                style={{
                  position: "absolute",
                  top: 12,
                  left: "50%",
                  transform: "translateX(-50%)",
                  background: "rgba(245,158,11,0.92)",
                  color: "#090d14",
                  fontWeight: 700,
                  padding: "4px 12px",
                  borderRadius: 6,
                  zIndex: 15,
                }}
              >
                Click anywhere on campus ground to place: {placementMode}
              </div>
            )}

            <div className="hud-pill-overlay">
              <span>
                Native Buffer:{" "}
                <strong style={{ color: perf?.nativeWidth === 3840 ? "#2dd4bf" : "#f8fafc" }}>
                  {perf ? `${perf.nativeWidth}×${perf.nativeHeight}` : resolution}
                </strong>{" "}
                (Display: {perf ? `${perf.displayWidth}×${perf.displayHeight}` : "..."})
              </span>
              <span>FPS: <strong>{perf?.fps ?? "--"}</strong> ({perf?.frameTimeMs ?? "--"} ms)</span>
              <span>Draws: {perf?.drawCalls ?? "--"}</span>
              <span>Tris: {perf ? (perf.triangles / 1000).toFixed(1) + "k" : "--"}</span>
              <span>{perf?.webgl2 ? "WebGL2" : "WebGL"} · WebGPU: {perf?.webgpuAvailable ? "Ready" : "No"}</span>
            </div>
          </div>

          {/* RIGHT SCIENTIFIC TELEMETRY DRAWER */}
          {panelsOpen && (
            <aside className="side-drawer right">
              {/* Onboard 128x96 Observation */}
              <div className="card">
                <h3 className="card-title">
                  <span>Genuine Controller Camera (128×96)</span>
                  <span className="tag-badge">{frame?.observation.camera_health ?? "unavailable"}</span>
                </h3>
                <div className="cam-feed-box">
                  {onboardCamSrc ? (
                    <img src={onboardCamSrc} alt="PyBullet 128x96 controller camera" />
                  ) : (
                    <span style={{ fontSize: 11, color: "#64748b", textAlign: "center", padding: 10 }}>
                      128×96 PyBullet Camera Offline ({simMode === "preview" ? "Visual Preview Only" : "Awaiting Frame"})
                    </span>
                  )}
                </div>
                <p style={{ margin: "5px 0 6px", fontSize: 10.5, color: "#94a3b8" }}>
                  Note: Three.js 4K viewport is presentation-only; VIGIL controllers consume 128×96 PyBullet RGB frames.
                </p>
                <div className="kv-grid">
                  <span className="kv-label">Capture / Age</span>
                  <span className="kv-val">
                    {formatMaybe(frame?.observation.capture_s, 2, "s")} / {formatMaybe(frame?.observation.frame_age_s, 2, "s")}
                  </span>
                  <span className="kv-label">Whiskers (L / R)</span>
                  <span className={`kv-val ${frame?.observation.whisker_left || frame?.observation.whisker_right ? "red" : ""}`}>
                    {frame ? `${frame.observation.whisker_left ? "HIT" : "clear"} / ${frame.observation.whisker_right ? "HIT" : "clear"}` : "N/A"}
                  </span>
                </div>
              </div>

              {/* Physical Kinematics & Timing */}
              <div className="card">
                <h3 className="card-title">PyBullet Kinematics &amp; Latency</h3>
                <div className="kv-grid">
                  <span className="kv-label">Position (x, y)_pb</span>
                  <span className="kv-val">
                    {frame ? `(${frame.rover.position_pb[0].toFixed(2)}, ${frame.rover.position_pb[1].toFixed(2)}) m` : "N/A"}
                  </span>
                  <span className="kv-label">Speed / Goal Dist</span>
                  <span className="kv-val teal">
                    {formatMaybe(activeSpeedMps, 2, " m/s")} · {formatMaybe(frame?.goal_distance_m, 2, " m")}
                  </span>
                  <span className="kv-label">Action Command</span>
                  <span className="kv-val">{frame?.action_command ?? "N/A"}</span>
                  <span className="kv-label">Body Contacts</span>
                  <span className={`kv-val ${(frame?.total_contact_events ?? 0) > 0 ? "red" : "teal"}`}>
                    {frame ? `${frame.total_contact_events} events` : "N/A"}
                  </span>
                  <span className="kv-label">IMU Gyro Z / Accel X</span>
                  <span className="kv-val na">
                    {formatMaybe(frame?.observation.imu_gyro_z_rad_s, 3)} / {formatMaybe(frame?.observation.imu_accel_x_m_s2, 2)}
                  </span>
                  <span className="kv-label">Loop / 50ms Budget</span>
                  <span className={`kv-val ${frame?.timing.deadline_missed ? "red" : ""}`}>
                    {formatMaybe(frame?.timing.total_control_loop_ms, 1, " ms")}
                  </span>
                </div>
              </div>

              {/* Biological & Feature Signals (Strictly Non-Invented) */}
              <div className="card">
                <h3 className="card-title">
                  <span>Neural &amp; Biological Signals</span>
                  <span className="tag-badge">{frame?.neural?.validation_status ?? "N/A"}</span>
                </h3>
                <div style={{ fontSize: 10.5, color: "#94a3b8", marginBottom: 4 }}>
                  T4/T5 Spatial Motion Channels (13-dim DualPathwayT4T5Vision)
                </div>
                {t4t5Arr ? (
                  <div className="bars-row">
                    {t4t5Arr.slice(0, 13).map((v, i) => (
                      <div
                        key={i}
                        className="bar-cell"
                        title={`ch[${i}]=${v.toFixed(4)}`}
                        style={{
                          height: `${Math.max(8, Math.round((Math.abs(v) / maxT4T5) * 100))}%`,
                          background: v >= 0 ? "#14b8a6" : "#f59e0b",
                        }}
                      />
                    ))}
                  </div>
                ) : (
                  <div style={{ fontSize: 11, color: "#64748b", padding: "6px 0" }}>
                    N/A (T4/T5 pathway signals inactive in disconnected preview)
                  </div>
                )}

                <div className="kv-grid" style={{ marginTop: 8 }}>
                  <span className="kv-label">LC4 Raw / LPLC2 Loom</span>
                  <span className="kv-val">
                    {formatMaybe(frame?.neural?.lc4_raw_looming, 3)} / {formatMaybe(frame?.neural?.lplc2_residual_looming, 3)}
                  </span>
                  <span className="kv-label">CX Heading / Uncert.</span>
                  <span className="kv-val">
                    {formatMaybe(frame?.neural?.cx_heading_rad, 3)} / {formatMaybe(frame?.neural?.cx_heading_uncertainty_rad, 3)}
                  </span>
                  <span className="kv-label">Pred. Belief Threat</span>
                  <span className="kv-val">{formatMaybe(frame?.neural?.predictive_belief_threat, 3)}</span>
                  <span className="kv-label">IPM Clear / Override</span>
                  <span className="kv-val">
                    {formatMaybe(frame?.neural?.ipm_clearance_m, 2, "m")} /{" "}
                    {frame?.neural?.safety_arbitrator_override === null || frame?.neural?.safety_arbitrator_override === undefined
                      ? "N/A"
                      : String(frame.neural.safety_arbitrator_override)}
                  </span>
                </div>
              </div>

              {/* Occupancy Memory */}
              <div className="card">
                <h3 className="card-title">Sensor Occupancy Memory</h3>
                <OccupancyCanvas occupancy={frame?.occupancy ?? null} />
              </div>

              {/* Hardware & GPU Telemetry */}
              <div className="card">
                <h3 className="card-title">Browser GPU &amp; VRAM Resources</h3>
                <div className="kv-grid">
                  <span className="kv-label">Renderer</span>
                  <span className="kv-val" style={{ maxWidth: 165, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {perf?.gpuRenderer ?? "..."}
                  </span>
                  <span className="kv-label">Geo / Tex Buffers</span>
                  <span className="kv-val">
                    {perf ? `${perf.geometries} / ${perf.textures}` : "--"}
                  </span>
                  <span className="kv-label">JS Heap</span>
                  <span className="kv-val">{perf?.jsHeapMb !== null && perf?.jsHeapMb !== undefined ? `${perf.jsHeapMb} MB` : "N/A"}</span>
                </div>
              </div>
            </aside>
          )}
        </div>

      {/* BOTTOM REAL-TIME SCIENTIFIC INSTRUMENTATION STRIP */}
      {tab !== "malecns" && panelsOpen && (
        <section className="bottom-strip">
          <div className="bottom-card">
            <h3 className="card-title" style={{ marginBottom: 4 }}>
              <span>Neural Activity (Honest Signal Channels)</span>
              <span className="tag-badge">{frame?.neural ? frame.neural.model_id ?? "Live" : "Offline / N/A"}</span>
            </h3>
            <div className="spark-grid">
              {(
                [
                  ["T4/T5 Motion", neuralHist.t4t5, "#14b8a6"],
                  ["LC4/LPLC2 Loom", neuralHist.loom, "#f59e0b"],
                  ["CX Heading", neuralHist.cx, "#38bdf8"],
                  ["DN Readout", neuralHist.dn, "#f43f5e"],
                ] as const
              ).map(([title, vals, col]) => {
                const maxV = Math.max(0.05, ...vals.map((v) => Math.abs(v)));
                return (
                  <div key={title} className="spark-box">
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#94a3b8" }}>
                      <span>{title}</span>
                      <span style={{ color: vals.length ? col : "#64748b" }}>
                        {vals.length ? vals[vals.length - 1].toFixed(3) : "N/A"}
                      </span>
                    </div>
                    <svg viewBox="0 0 100 28" style={{ width: "100%", height: 26 }}>
                      {vals.length > 1 ? (
                        <polyline
                          fill="none"
                          stroke={col}
                          strokeWidth="1.8"
                          points={vals
                            .map((v, i) => {
                              const x = (i / Math.max(1, vals.length - 1)) * 100;
                              const y = 24 - Math.min(1, Math.abs(v) / maxV) * 20;
                              return `${x.toFixed(1)},${y.toFixed(1)}`;
                            })
                            .join(" ")}
                        />
                      ) : (
                        <line x1="0" y1="22" x2="100" y2="22" stroke="#334155" strokeDasharray="3 3" strokeWidth="1" />
                      )}
                    </svg>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="bottom-card">
            <h3 className="card-title" style={{ marginBottom: 4 }}>
              <span>MaleCNS Connectome Architecture (Verified)</span>
              <button className="ui-btn" style={{ padding: "1px 6px", fontSize: 10 }} onClick={() => setTab("malecns")}>
                Open 3D Explorer
              </button>
            </h3>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "3px 14px", fontSize: 11 }}>
              <span className="kv-label">Full Traced CNS</span>
              <span className="kv-val teal">165,122 neurons</span>
              <span className="kv-label">Mode 3 / Edges</span>
              <span className="kv-val">1,674 / 35,057</span>
              <span className="kv-label">Relay Variant (+LP)</span>
              <span className="kv-val">3,147 (3.72× gain, untrain.)</span>
            </div>
          </div>

          <div className="bottom-card">
            <h3 className="card-title" style={{ marginBottom: 4 }}>
              <span>Presentation &amp; Native Buffer Sync</span>
              <span className="tag-badge">{quality}</span>
            </h3>
            <div style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: "3px 10px", fontSize: 11 }}>
              <span className="kv-label">Native / Display</span>
              <span className="kv-val teal">
                {perf ? `${perf.nativeWidth}×${perf.nativeHeight} / ${perf.displayWidth}×${perf.displayHeight}` : resolution}
              </span>
              <span className="kv-label">Triangles / Draws</span>
              <span className="kv-val">{perf ? `${(perf.triangles / 1000).toFixed(1)}k / ${perf.drawCalls}` : "--"}</span>
              <span className="kv-label">Control Loop Latency</span>
              <span className="kv-val">{formatMaybe(frame?.timing.total_control_loop_ms, 1, " ms")}</span>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}

export default App;
