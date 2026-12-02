# E.4-G0 frozen-controller development panel

Ordinary execution now delivers native sensor observations; obstacle visibility checks no longer control camera refresh. The explicit actual arm also passes native observations through. Only declared visual interventions can replace pixels. The sham edits a disjoint region and preserves target pixels. Historical sham results describe the previous implementation.

| Controller | Old goals | Corrected goals | Gains | Losses | Old contact events | Corrected contact events |
|---|---:|---:|---:|---:|---:|---:|
| A_frozen_e2 | 7 | 10 | 3 | 0 | 2 | 0 |
| B_geom_no_info | 1 | 2 | 1 | 0 | 0 | 0 |
| C_explicit_voi | 5 | 6 | 1 | 0 | 0 | 0 |
| D_learned_existing | 5 | 5 | 0 | 0 | 0 | 0 |
| E_learned_relational | 4 | 5 | 1 | 0 | 0 | 0 |
| F_control_conventional | 5 | 7 | 2 | 0 | 0 | 0 |
| F_control_random_enc | 4 | 4 | 0 | 0 | 1 | 0 |
| Blind_Fixed_Right | 0 | 0 | 0 | 0 | 14 | 14 |

The audit recounted 240 controller/episode combinations and 45804 ordinary observation ticks. All ordinary image hashes, capture identities, action sequences and physical outcomes passed the actual-arm comparison. Model files and manifests matched the frozen Git revision. The 30 episodes are development data; they are reused across controllers.

The per-tick gzip files, mutation output, evaluator diff, historical source, representative camera/trajectory replays and test logs accompany this report. This was a behavioral reevaluation with timing constraints disabled. It supplies no new operational latency estimate.

### Reproduce from D:\rover

~~~powershell
.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p test_e4_delivery.py -v
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_delivery_mutations.py
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_frozen_panel.py
.\rover-python.ps1 VIGIL_NEURO_FINAL\e4_delivery_report.py
~~~
