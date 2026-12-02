import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,'VIGIL_NEURO_FINAL')
from p712_dataset import intervene,episode_tasks,ACTIONS
p=Path('runs/p712/full')
for seed,split in [(70036,'train'),(70039,'test')]:
 a=intervene(next(t for t in episode_tasks() if t[1]==seed))
 with np.load(p/f'{split}.npz') as d:
  mask=d['episode_id']==seed
  for k in d.files: np.testing.assert_array_equal(a[k], d[k][mask],err_msg=k)
 for i in np.flatnonzero(a['protected_body_contact']):
  print(seed,int(a['tick'][i]),ACTIONS[a['action'][i]],bool(a['contact_at_start'][i]),a['protected_time_to_contact_s'][i],flush=True)
