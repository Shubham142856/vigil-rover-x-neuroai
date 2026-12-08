import {
  CONTRACT_VERSION,
  type CommandAck,
  type CommandError,
  type CommandPayload,
  type CommandRequest,
  type EnvironmentManifest,
  type ServerHandshake,
  type SimulationCapabilities,
  type TelemetryFrame,
} from "../contract/types";
import type { ProviderListener, SimulationProvider } from "./provider";

/**
 * Live WebSocket + REST client adhering strictly to docs/BACKEND_INTEGRATION_CONTRACT.md.
 * Connects to Claude Code's Python FastAPI/PyBullet server (ws://127.0.0.1:8765/ws/telemetry).
 */
export class LiveWebSocketProvider implements SimulationProvider {
  public readonly mode = "live" as const;
  public statusBanner = "LIVE PYBULLET BACKEND — CONNECTING...";

  private readonly wsUrl: string;
  private readonly restBaseUrl: string;
  private ws: WebSocket | null = null;
  private listener: ProviderListener | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private closedByUser = false;
  private lastManifest: EnvironmentManifest | null = null;
  private lastCaps: SimulationCapabilities | null = null;
  private pending = new Map<string, (resp: CommandAck | CommandError) => void>();

  constructor(wsUrl = "ws://127.0.0.1:8765/ws/telemetry", restBaseUrl = "http://127.0.0.1:8765/api/v1") {
    this.wsUrl = wsUrl;
    this.restBaseUrl = restBaseUrl;
  }

  async connect(listener: ProviderListener): Promise<void> {
    this.listener = listener;
    this.closedByUser = false;
    this.openSocket();
  }

  private openSocket(): void {
    if (this.closedByUser) return;
    try {
      const sock = new WebSocket(this.wsUrl);
      this.ws = sock;
      sock.onopen = () => {
        this.statusBanner = "LIVE PYBULLET + CONTROLLER BACKEND CONNECTED";
        this.listener?.onConnectionChange?.(true, this.statusBanner);
        sock.send(JSON.stringify({ type: "hello", contract_version: CONTRACT_VERSION }));
      };
      sock.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as
            | ServerHandshake
            | EnvironmentManifest
            | TelemetryFrame
            | CommandAck
            | CommandError;
          if (msg.type === "handshake") {
            this.lastCaps = msg.capabilities;
            if (this.lastManifest) this.listener?.onHandshake?.(msg.capabilities, this.lastManifest);
          } else if (msg.type === "environment_manifest") {
            this.lastManifest = msg;
            if (this.lastCaps) this.listener?.onHandshake?.(this.lastCaps, msg);
            this.listener?.onManifest?.(msg);
          } else if (msg.type === "telemetry_frame") {
            this.listener?.onTelemetry?.(msg);
          } else if (msg.type === "command_ack" || msg.type === "command_error") {
            const resolve = this.pending.get(msg.request_id);
            if (resolve) {
              this.pending.delete(msg.request_id);
              resolve(msg);
            }
          }
        } catch (err) {
          console.warn("Malformed WebSocket frame:", err);
        }
      };
      sock.onclose = () => {
        this.ws = null;
        this.statusBanner = "LIVE BACKEND DISCONNECTED — RECONNECTING...";
        this.listener?.onConnectionChange?.(false, this.statusBanner);
        if (!this.closedByUser) {
          this.reconnectTimer = globalThis.setTimeout(() => this.openSocket(), 2000);
        }
      };
      sock.onerror = () => {
        sock.close();
      };
    } catch {
      this.statusBanner = "LIVE BACKEND UNREACHABLE";
      this.listener?.onConnectionChange?.(false, this.statusBanner);
    }
  }

  disconnect(): void {
    this.closedByUser = true;
    if (this.reconnectTimer !== null) {
      globalThis.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    for (const [id, fn] of this.pending.entries()) {
      fn({
        type: "command_error",
        request_id: id,
        command: "pause",
        ok: false,
        code: "BACKEND_BUSY",
        error: "Disconnected before response",
      });
    }
    this.pending.clear();
  }

  async sendCommand(payload: CommandPayload): Promise<CommandAck | CommandError> {
    const request_id = `req-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`;
    const req: CommandRequest = {
      type: "command",
      request_id,
      timestamp_ms: Date.now(),
      payload,
    };

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      return new Promise((resolve) => {
        const timer = globalThis.setTimeout(() => {
          this.pending.delete(request_id);
          resolve({
            type: "command_error",
            request_id,
            command: payload.command,
            ok: false,
            code: "BACKEND_BUSY",
            error: "Command acknowledgement timed out",
          });
        }, 4000);
        this.pending.set(request_id, (resp) => {
          globalThis.clearTimeout(timer);
          resolve(resp);
        });
        this.ws!.send(JSON.stringify(req));
      });
    }

    // Fallback HTTP REST endpoint
    try {
      const res = await fetch(`${this.restBaseUrl}/commands`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      });
      return (await res.json()) as CommandAck | CommandError;
    } catch (err) {
      return {
        type: "command_error",
        request_id,
        command: payload.command,
        ok: false,
        code: "BACKEND_BUSY",
        error: err instanceof Error ? err.message : "Backend unreachable",
      };
    }
  }
}
