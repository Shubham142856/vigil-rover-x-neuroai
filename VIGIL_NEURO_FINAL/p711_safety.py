"""P7.11 experimental supervisor for the frozen P7.10 motion lattice."""
from motion_lattice_planner import MotionLatticePlanner


class EmergencyBrakePlanner(MotionLatticePlanner):
    """Give the existing imminent-clearance signal final authority over motion."""

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.braking_to_rest = False

    def reset(self):
        super().reset()
        self.braking_to_rest = False

    def step(self, obs, occ_map, belief_snap, integrity, vis_out, m4_preds=None,
             m8_preds=None, trace_out=None, prev_action="brake", ipm_out=None, **kwargs):
        emergency, _, reason = self._dynamic_threat_check(
            obs, belief_snap, integrity, vis_out, occ_map.speed, prev_action, ipm_out
        )
        if emergency or (self.braking_to_rest and abs(occ_map.speed) > 0.01):
            self.braking_to_rest = True
            self.plan.clear()
            self.plan_name = "emergency_brake"
            if trace_out is not None:
                trace_out.update(plan_name=self.plan_name, stopping=True)
            return "brake", "p711:" + (reason if emergency else "braking_to_rest")
        self.braking_to_rest = False
        return super().step(obs, occ_map, belief_snap, integrity, vis_out, m4_preds,
                            m8_preds, trace_out, prev_action, ipm_out, **kwargs)
