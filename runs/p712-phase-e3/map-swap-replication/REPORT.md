# Occupancy-map swap replication

All archived single-frame and sustained withholding comparisons with an executed-action difference are included. The donor map replaces the full occupancy estimator immediately after its sensor update, from first reveal through the original first action divergence. Only identical action prefixes and aligned physical poses are eligible. Subsequent simulation runs freely.

| Seed | Mask | Divergence tick | Actual / masked actions | Actual map into masked / masked map into actual actions at that tick | Goals: actual / masked / actual map into masked / masked map into actual | Contacts in the same order |
|---|---|---:|---|---|---|---|
| 912000 | sustained_withheld | 76 | left / forward | forward / left | 1 / 0 / 0 / 1 | 0 / 0 / 1 / 0 |
| 912100 | sustained_withheld | 80 | left / forward | forward / left | 0 / 0 / 0 / 0 | 0 / 1 / 1 / 0 |
| 912200 | withheld | 99 | forward / left | forward / left | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 912200 | sustained_withheld | 64 | slow / forward | forward / forward | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

All historical baseline goals, contact-event counts, reported progress, duration and first action divergence reproduced. Both self-swaps preserved full action sequences and outcomes in every comparison. This is a conditional mechanism test on selected action-divergent cases. Two window lengths on one seed are dependent observations. A whole-estimator transplant does not isolate individual grid cells, neural activity, or deliberate information seeking.
