import json,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,'VIGIL_NEURO_FINAL')
import p710_matched_eval as ev
from p711_crossing import MotionConfirmedPlanner
old=Path('runs/p700-threat-loop/gpu/p700_weights.npz')
new=Path('runs/p710-gpu/p710_weights.npz')
record=json.loads(Path('runs/p711-new-device/MotionConfirmedPlanner-cache-check.json').read_text())
for seed,scenario in [(74007,'warehouse_forklift_cross'),(78009,'corridor_pedestrian')]:
 ens=ev._get_assets(old)['ensemble']; expected=next(x for x in record if x['seed']==seed)
 with patch.object(ev,'MotionLatticePlanner',MotionConfirmedPlanner),patch.object(ens,'predict_actions',side_effect=AssertionError('unexpected learned inference')) as spy:
  row=ev.run_matched_episode(scenario,'lattice_sensor_only',seed,old,'real_world','audit',120)
 keys=['actions','body_collisions','collision_free_goal_completion','permanent_stall']
 print(seed,'predict calls',spy.call_count,'reproduced',all(row[k]==expected[k] for k in keys),'contacts/goal',row['body_collisions'],row['collision_free_goal_completion'],flush=True)
for weights in (old,new):
 ens=ev._get_assets(weights)['ensemble']
 with patch.object(ens,'predict_actions',wraps=ens.predict_actions) as spy:
  task=ev.holdout_tasks_list('lattice_bio_terminal',str(weights),80)[0]
  row=ev.run_matched_episode(*task[:3],weights,*task[4:])
 print('bio',weights,spy.call_count,row['seed'],row['collision_free_goal_completion'],row['actions'],flush=True)

