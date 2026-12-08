import type {
  CommandAck,
  CommandError,
  CommandPayload,
  EnvironmentManifest,
  SimulationCapabilities,
  SimulationMode,
  TelemetryFrame,
} from "../contract/types";

export interface ProviderListener {
  onHandshake?: (caps: SimulationCapabilities, manifest: EnvironmentManifest) => void;
  onManifest?: (manifest: EnvironmentManifest) => void;
  onTelemetry?: (frame: TelemetryFrame) => void;
  onConnectionChange?: (connected: boolean, statusText: string) => void;
}

export interface SimulationProvider {
  readonly mode: SimulationMode;
  readonly statusBanner: string;
  connect(listener: ProviderListener): Promise<void>;
  disconnect(): void;
  sendCommand(payload: CommandPayload): Promise<CommandAck | CommandError>;
  setPlaybackRate?(rate: number): void;
  selectReplayVariant?(replayTag: string, branchKey: "A_go" | "A_wait" | "B_go" | "B_wait"): void;
}
