"""Stage 5: Unified Biological/Conventional Sensorimotor Interface & Embodied Adapters.

Provides one strict zero-oracle contract connecting onboard perception/memory/goal
observations to interchangeable controllers:
  1. Mode 1: MaleCNS Whole-CNS Spiking Reference (Shiu et al. 2024 LIF)
  2. Mode 2: MaleCNS Functional Reduced Firing-Rate & Structural Planner
  3. Mode 3: MaleCNS Distilled Real-Time Sparse Subnetwork (<50 ms budget)
  4. Conventional Matched Baseline / Ablation / Rewired Controls

Strictly isolates:
  - SensorObservationAdapter: converts legal onboard camera/IMU/encoder/whisker
    features (155+14 dims or raw sensor histories) to neural sensory population drives.
  - EmbodiedMotorIntentAdapter: decodes bilateral DNa/DNb/DNp + VNC + AN readouts
    to differential-drive wheel-intent kinematics:
        v_cmd = (r/2)*(omega_R + omega_L)
        psi_dot_cmd = (r/d)*(omega_R - omega_L)
    and multi-step lookahead trajectory utilities without bypassing external safety.
  - ORACLE_KEYS runtime guard: rejects simulator truth keys on every call.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

# `.venv-malecns` (CuPy CUDA + PyArrow) intentionally omits PyBullet; guard simulator imports
# while preserving the exact canonical constants verified in blindspot_dataset / e4_bio_crossing_features.
try:
    from blindspot_dataset import ORACLE_KEYS
except ImportError:
    ORACLE_KEYS = frozenset(
        {
            "x_m",
            "y_m",
            "yaw_rad",
            "speed_m_s",
            "body_contact",
            "body_contact_events",
            "scene",
            "fault",
            "hidden_present",
            "hidden_side",
            "world_variant",
            "future_contact",
        }
    )

try:
    from e4_bio_crossing_features import CAND_DIM, STATE_DIM
except ImportError:
    CAND_DIM = 14
    STATE_DIM = 155

if TYPE_CHECKING:
    from e4_bio_crossing_planner import BioCrossingPlanner
    from sensor_occupancy_map import SensorLocalOccupancyMap


WHEEL_RADIUS_M = 0.032
WHEELBASE_M = 0.140
MAX_FORWARD_M_S = 0.35
SLOW_FORWARD_M_S = 0.12
TURN_YAW_RATE_RAD_S = 1.0


FUNCTIONAL_CIRCUITS: Tuple[str, ...] = (
    "t4t5_directional_motion",
    "lc4_lplc2_looming",
    "central_complex_heading",
    "recurrent_temporal_memory",
    "dynamic_predictive_belief",
    "causal_active_perception",
    "descending_command_circuitry",
    "vnc_ascending_feedback",
)


@dataclass(frozen=True)
class InterfaceContractSpec:
    """Explicit sensor/motor/safety interface bounds shared across all CNS modes."""

    obs_state_dim: int = STATE_DIM          # 155 onboard features (shared + 0.60s temporal)
    cand_prefix_dim: int = CAND_DIM         # 14 action-prefix features (K=10 ticks = 0.50s)
    control_dt_s: float = 0.05              # 20 Hz control period (50 ms tick deadline)
    control_budget_ms: float = 48.0
    cam_dt_s: float = 0.10                  # 10 Hz camera rate (96x128 uint8)
    wheel_radius_m: float = WHEEL_RADIUS_M
    wheelbase_m: float = WHEELBASE_M
    max_speed_m_s: float = MAX_FORWARD_M_S
    max_yaw_rate_rad_s: float = TURN_YAW_RATE_RAD_S
    discrete_actions: Tuple[str, ...] = ("forward", "slow", "brake", "left", "right")


class NeuralControllerBackend(Protocol):
    """Protocol satisfied by Mode 1/2/3 MaleCNS modules and conventional matched baselines."""

    mode_name: str

    def reset(self) -> None:
        ...

    def score_candidates(
        self,
        state_vec: np.ndarray,
        cand_matrix: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Return {'p_risk', 'pred_prog', 'pred_util', 'v_intent', 'yaw_rate_intent'}."""
        ...


class SensorObservationAdapter:
    """Projects strictly non-oracle onboard state & candidate vectors into CNS sensory currents."""

    def __init__(
        self,
        spec: InterfaceContractSpec = InterfaceContractSpec(),
        input_slices: Optional[Dict[str, slice]] = None,
    ):
        self.spec = spec
        # Semantic partition of the verified 155-dim STATE_DIM input vector
        # (matches e4_bio_crossing_features.py layout exactly):
        #   [0:7]    O_static (IPM clear, brightness, contrast, raw/res LPLC2, res LC4)
        #   [7:47]   M_t (4x5 ego polar occupancy & knownness)
        #   [47:53]  H_t (cos(alpha_g), sin(alpha_g), d_goal/2, h_unc/0.5, speed/0.35, cam_ok)
        #   [53:155] 6x17 temporal motion + meta window
        self.slices = input_slices or {
            "looming_optic": slice(0, 7),
            "spatial_occ": slice(7, 47),
            "goal_heading": slice(47, 53),
            "temporal_t4t5": slice(53, 155),
        }

    @staticmethod
    def assert_oracle_free(obs: Optional[dict]) -> None:
        """Fail closed if any simulator oracle key enters sensor preprocessing."""
        if obs is not None and not ORACLE_KEYS.isdisjoint(obs):
            bad = sorted(ORACLE_KEYS.intersection(obs.keys()))
            raise AssertionError(f"Oracle keys forbidden at sensor interface: {bad}")

    def extract_pathway_drives(self, state_vec: np.ndarray) -> Dict[str, np.ndarray]:
        """Decompose flat onboard vector into anatomically aligned sensory channel blocks."""
        s = np.asarray(state_vec, dtype=np.float32)
        if s.ndim == 1:
            s = s[None, :]
        if s.shape[1] != self.spec.obs_state_dim:
            raise ValueError(f"Expected state dim {self.spec.obs_state_dim}, got {s.shape[1]}")
        return {k: s[:, sl] for k, sl in self.slices.items()}


class EmbodiedMotorIntentAdapter:
    """Translates bilateral MaleCNS motor-intent readouts to rover wheel commands & safety gate."""

    def __init__(self, spec: InterfaceContractSpec = InterfaceContractSpec()):
        self.spec = spec

    def differential_drive_kinematics(self, omega_l_rad_s: np.ndarray | float, omega_r_rad_s: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
        """Compute physical differential-drive (v, yaw_rate) from wheel angular velocities."""
        wl = np.asarray(omega_l_rad_s, dtype=np.float64)
        wr = np.asarray(omega_r_rad_s, dtype=np.float64)
        v = 0.5 * self.spec.wheel_radius_m * (wr + wl)
        psi_dot = (self.spec.wheel_radius_m / self.spec.wheelbase_m) * (wr - wl)
        return (
            np.clip(v, -self.spec.max_speed_m_s, self.spec.max_speed_m_s),
            np.clip(psi_dot, -self.spec.max_yaw_rate_rad_s, self.spec.max_yaw_rate_rad_s),
        )

    def intent_to_discrete_command(
        self,
        v_intent_m_s: float,
        psi_dot_intent_rad_s: float,
        turn_thresh_rad_s: float = 0.35,
    ) -> str:
        """Discretize continuous motor intent into valid Simulator command before external shield."""
        if abs(psi_dot_intent_rad_s) >= turn_thresh_rad_s:
            return "left" if psi_dot_intent_rad_s > 0.0 else "right"
        if v_intent_m_s >= 0.23:
            return "forward"
        if v_intent_m_s >= 0.06:
            return "slow"
        return "brake"


class ShadowProtectedExecutive:
    """Shadow-only wrapper keeping frozen planner + external safety shield authoritative.

    Stage 6 & 8 gate compliance: records neural predictions and motor-intent diagnostics
    on identical observations alongside the frozen Arm D executive without overriding
    physical action execution until formal review & calibration gates pass.
    """

    def __init__(
        self,
        frozen_planner: BioCrossingPlanner,
        neural_backend: Optional[NeuralControllerBackend] = None,
    ):
        self.frozen_planner = frozen_planner
        self.neural_backend = neural_backend
        self.adapter = SensorObservationAdapter()
        self.motor_adapter = EmbodiedMotorIntentAdapter()
        self.shadow_log: List[dict] = []

    def reset(self) -> None:
        self.frozen_planner.reset()
        if self.neural_backend is not None:
            self.neural_backend.reset()
        self.shadow_log.clear()

    def step_shadow(
        self,
        obs: dict,
        occ_map: SensorLocalOccupancyMap,
        belief_snap: dict,
        integrity,
        vis_out: dict,
        goal_xy: Tuple[float, float],
        prev_action: str,
        state_vec: np.ndarray,
        cand_matrix: Optional[np.ndarray] = None,
        ipm_out: Optional[dict] = None,
        deadline_ms: Optional[float] = None,
    ) -> Tuple[str, str, Optional[dict]]:
        """Execute authoritative frozen planner while logging shadow MaleCNS response."""
        self.adapter.assert_oracle_free(obs)
        step_kwargs = {
            "obs": obs,
            "occ_map": occ_map,
            "belief_snap": belief_snap,
            "integrity": integrity,
            "vis_out": vis_out,
            "goal_xy": goal_xy,
            "prev_action": prev_action,
            "ipm_out": ipm_out,
            "state_vec": state_vec,
        }
        if deadline_ms is not None:
            step_kwargs["deadline_ms"] = deadline_ms
        action, reason = self.frozen_planner.step(**step_kwargs)
        shadow = None
        if self.neural_backend is not None and cand_matrix is not None and len(cand_matrix) > 0:
            preds = self.neural_backend.score_candidates(state_vec, cand_matrix)
            shadow = {
                "time_s": round(float(obs["time_s"]), 4),
                "backend": self.neural_backend.mode_name,
                "executed_action": action,
                "p_risk": [round(float(x), 4) for x in np.asarray(preds["p_risk"]).ravel()[:6]],
                "pred_util": [round(float(x), 4) for x in np.asarray(preds["pred_util"]).ravel()[:6]],
                "v_intent": float(np.asarray(preds.get("v_intent", [0.0])).ravel()[0]),
                "yaw_rate_intent": float(np.asarray(preds.get("yaw_rate_intent", [0.0])).ravel()[0]),
            }
            self.shadow_log.append(shadow)
        return action, reason, shadow


def mirror_crossing_batch(s_batch: np.ndarray, c_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy left<->right reflection for [N, 155|171] states & [N, 14|18] candidates.

    Avoids importing PyBullet-dependent rollout modules so GPU CUDA training scripts
    inside `.venv-malecns` remain lightweight and PyBullet-free.
    """
    s = np.array(s_batch, dtype=np.float32, copy=True)
    c = np.array(c_batch, dtype=np.float32, copy=True)

    # Shared polar memory M_t (7..47): 2 x 4 ranges x 5 bearings -> flip bearing axis
    m0, m1 = 7, 47
    m = s[:, m0:m1].reshape(-1, 2, 4, 5)
    s[:, m0:m1] = m[:, :, :, ::-1].reshape(-1, 40)

    # Shared H_t: sin(alpha_goal) at index 48 -> negate
    s[:, 48] = -s[:, 48]

    # Temporal slots [N, 6, 17] spanning [53..155): mirror L<->R sectors + flip H sign + gyro_z
    t_view = s[:, 53:155].reshape(-1, 6, 17)
    b = t_view[:, :, :13].copy()
    t_view[:, :, 0:3] = -b[:, :, [2, 1, 0]]
    t_view[:, :, 3:6] = b[:, :, [5, 4, 3]]
    t_view[:, :, 6:9] = b[:, :, [8, 7, 6]]
    t_view[:, :, 9:12] = -b[:, :, [11, 10, 9]]
    t_view[:, :, 15] = -t_view[:, :, 15]
    s[:, 53:155] = t_view.reshape(-1, 102)

    # Dynamic predictive belief tail [155..171): mirror rel_y (2, 9) and rel_vy (4, 11)
    if s.shape[1] >= 171:
        for idx in (2, 4, 9, 11):
            s[:, 155 + idx] = -s[:, 155 + idx]

    # Candidate prefix features: cross_end (2), sin(dyaw) (3), signed_turn_frac (9)
    c[:, 2] = -c[:, 2]
    c[:, 3] = -c[:, 3]
    c[:, 9] = -c[:, 9]
    return s, c


def resolution_iv_fractional_factorial() -> List[Dict[str, bool]]:
    """Generate a 16-run Resolution-IV fractional factorial design over 8 functional circuits.

    Generators (D=ABC, E=BCD, F=ACD, G=ABD, H=ABCD) keep main effects unconfounded
    with two-factor interactions and cover full-connected baseline (all True) in row 0.
    Paired pathway interactions can then target top discovered active hubs.
    """
    designs: List[Dict[str, bool]] = []
    # 4 base generators A, B, C, H -> 16 balanced +-1 combinations; fold so row 0 is full 8/8
    for idx in range(16):
        a = 1 if (idx & 1) == 0 else -1
        b = 1 if (idx & 2) == 0 else -1
        c = 1 if (idx & 4) == 0 else -1
        d = 1 if (idx & 8) == 0 else -1
        vals = [
            a,
            b,
            c,
            d,
            a * b * c,
            b * c * d,
            a * c * d,
            a * b * d,
        ]
        designs.append({name: (v > 0) for name, v in zip(FUNCTIONAL_CIRCUITS, vals)})
    return designs
