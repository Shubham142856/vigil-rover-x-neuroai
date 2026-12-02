"""Run deliberately defective delivery implementations in isolated Python processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TARGET="VIGIL_NEURO_FINAL/p712_phase_e3_eval.py"
CASES={
    "original_cached_delivery":"ObservationDeliveryTests.test_new_captures_after_reveal_reach_monitor",
    "false_capture_identity":"ObservationDeliveryTests.test_new_captures_after_reveal_reach_monitor",
    "unbounded_mask":"InterventionTests.test_mask_sham_duplicate_and_restoration",
    "progress_as_reveal":"InterventionTests.test_progress_alone_cannot_credit_reveal",
    "aliased_snapshot":"InterventionTests.test_mask_sham_duplicate_and_restoration",
}


def mutation(case):
    import p712_phase_e3_eval as ev
    import e4_delivery_witness as observer
    source=(ROOT/TARGET).read_text()
    if case=="original_cached_delivery":
        source=(ROOT/"runs/e4-g0-corrected/evaluator_before.py.txt").read_text(encoding="utf-8")
    else:
        changes={
            "false_capture_identity":("            irep = mon.step(obs, imu_enabled=True)","            obs=dict(obs, capture_s=obs['time_s'])\n            irep = mon.step(obs, imu_enabled=True)"),
            "unbounded_mask":('first_reveal or self.arm == "sustained_withheld"','True'),
            "progress_as_reveal":('"observed_reveal": bool(revealed)','"observed_reveal": bool(revealed or ev["goal_reached"])'),
            "aliased_snapshot":("    def capture_image(self, obs,", "    def __deepcopy__(self, memo):\n        return self\n\n    def capture_image(self, obs,"),
        }
        before, after=changes[case]
        assert source.count(before)==1
        source=source.replace(before,after)
    exec(compile(source,TARGET,"exec"),ev.__dict__)
    observer._run_episode=ev._run_episode
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName("test_e4_delivery."+CASES[case]))
    return 0 if len(result.failures)==1 and not result.errors else 1


if __name__=="__main__":
    if len(sys.argv)>1:
        sys.exit(mutation(sys.argv[1]))
    records={}
    for case in CASES:
        res=subprocess.run([sys.executable,"-B",__file__,case],capture_output=True,text=True)
        records[case]={"detected":res.returncode==0,"test":CASES[case],"output":res.stderr}
    (ROOT/"runs/e4-g0-corrected/mutations.json").write_text(json.dumps(records,indent=2))
    print({k:v["detected"] for k,v in records.items()})
    sys.exit(int(not all(v["detected"] for v in records.values())))
